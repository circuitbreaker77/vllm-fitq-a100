# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Flash.

- Routed experts, shared experts and the n-gram projection run on the FITQ kernels.
- `attn.wo_a` is unpacked to bf16: vLLM's A100 attention reads it directly, as eight blocks with an input each. An int8 kernel for it
  saved 12 us per layer when writing but lost for prompts, and using both made writing and reading the same text differ. Do not mix.
- The two n-gram tables (about 150 GiB) stay on the SSD. FITQ files of this model omit them; FITQ_ENGRAM_TABLE names a GGUF file
  that holds both as one Q6_K tensor, layer by layer.
- Split over cards by layers: layers 20-39 read context stored by layer 20, so vLLM relays it between the cards. It allows that only
  for its SM90/SM100 attention classes. The A100 class stores records the relay's copy kernel supports (288-byte context, 68-byte
  index keys); only the relay's index cache has to be the A100 one.
- vLLM also refuses drafting with that relay. It is safe: a step relays every row it writes, at slots that depend only on the
  position, so the step after a rejected draft overwrites and relays the same rows again.
- The drafter (`mtp.*`, DSpark) is stored unquantized. It stays so, in bf16, which holds its values exactly: 27 GiB on the last card.
"""
import functools
import os
import re

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts, UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.models.deepseek_v41.common import engram

from .dspark import validate_dspark_last_stage
from .q6k_table import Q6KTable
from .quant import FitqConfig


class FitqDeepseekV41Config(FitqConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for DeepSeek V4.1."""

    def may_unpack(self, name: str) -> bool:
        return name.endswith((".attn.wo_a.weight", ".attn.indexer.wk.weight")) or super().may_unpack(name)  # vLLM never quantizes the second (small)

    def get_quant_method(self, layer, prefix):
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
        if m and int(m[1]) >= self._decoder_layers():  # the drafter's layers are numbered after the model's
            if isinstance(layer, RoutedExperts):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        return UnquantizedLinearMethod() if prefix.endswith(".attn.wo_a") else super().get_quant_method(layer, prefix)

    def _install_table(self):
        # vLLM keeps this model's renaming rules on the instance, so it cannot hand them to us before building it.
        from vllm.models.deepseek_v41.nvidia.model import _make_deepseek_v4_weights_mapper

        self.apply_vllm_mapper(_make_deepseek_v4_weights_mapper("fp4"))
        from .ds_kv import install_ds_kv_shim
        from .dspark import install_dspark_shim

        install_dspark_shim()
        install_ds_kv_shim()
        if getattr(engram.Engram, "_fitq", False):
            return
        allow_relay()
        use_stored_head()
        original = engram.Engram._create_embedding

        def create(self, layout, index):
            quant = get_current_vllm_config().quant_config
            if isinstance(quant, FitqDeepseekV41Config):
                return EngramOnDisk(layout, index, file=quant.file)
            return original(self, layout, index)

        engram.Engram._create_embedding, engram.Engram._fitq = create, True


def use_stored_head():
    """vLLM builds this model's output head without a quantization config. Give it ours: half the bytes to read for every token."""
    from vllm.models.deepseek_v41.nvidia import model as ds

    stock = ds.ParallelLMHead

    class Head(stock):
        def __init__(self, *args, **kwargs):
            config = get_current_vllm_config().quant_config
            if isinstance(config, FitqDeepseekV41Config):
                kwargs.setdefault("quant_config", config)
            super().__init__(*args, **kwargs)

    ds.ParallelLMHead = Head


def allow_relay():
    from vllm.models.deepseek_v41.attention import _indexer_k_cache_head_dim
    from vllm.models.deepseek_v41.nvidia import model as ds
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer_uses_fp4, is_ampere
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer import AmpereIndexerCache

    if not is_ampere():
        return

    class AmpereRelay(ds.PipelineRelay):
        def __init__(self, vllm_config, prefix, incoming, outgoing):
            super().__init__(vllm_config, prefix, incoming, outgoing)
            self.index_row_bytes = _indexer_k_cache_head_dim(self.config.index_head_dim, indexer_uses_fp4(vllm_config))
            if self.index_cache is not None:
                stock = self.index_cache
                del self.context[stock.prefix]  # the new one registers itself under the same name
                self.index_cache = AmpereIndexerCache(
                    head_dim=self.index_row_bytes, dtype=torch.uint8, prefix=stock.prefix,
                    cache_config=vllm_config.cache_config, compress_ratio=stock.compress_ratio)

    build, boundaries_of, validate = ds.DeepseekV4Model.__init__, ds.get_pipeline_boundaries, ds._validate_pcp_kv_transfer

    @functools.wraps(build)
    def init(self, *, vllm_config, prefix=""):
        found = []

        def get_boundaries(config, ranges):
            found.extend(boundaries_of(config, ranges))
            return ()  # vLLM then neither refuses nor builds its relay

        def validate_then_relay(config):  # called next, before any layer exists: the relay's caches must be registered by then
            validate(config)
            if any(b.needs_relay for b in found):
                parallel = config.parallel_config
                if (parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) != (1, 1) or parallel.use_ubatching or config.kv_transfer_config is not None:
                    raise NotImplementedError("DeepSeek V4.1 split by layers: no context parallelism, microbatching or KV transfer")
                rank, none = ds.get_pp_group().rank_in_group, ds.PipelineBoundary()
                self.pipeline_relay = AmpereRelay(config, prefix, found[rank - 1] if rank else none, found[rank] if rank < len(found) else none)

        ds.get_pipeline_boundaries, ds._validate_pcp_kv_transfer = get_boundaries, validate_then_relay
        try:
            build(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            ds.get_pipeline_boundaries, ds._validate_pcp_kv_transfer = boundaries_of, validate
        spec, stages = vllm_config.speculative_config, vllm_config.parallel_config.pipeline_parallel_size
        if spec is not None and stages > 1:
            # vLLM's model cannot send the drafter's inputs from card to card. It need not, if the last card has all their layers.
            start, _ = ds.get_pp_indices(self.config.num_hidden_layers, stages - 1, stages)
            # Strict inequality: dev909 gives the previous stage an end_layer aux
            # slot, and DeepSeek can capture that same layer on the last stage.
            validate_dspark_last_stage(start, self.config.dspark_target_layer_ids)
            self.supports_aux_hidden_states_over_pp = True

    ds.DeepseekV4Model.__init__ = init


class EngramOnDisk(nn.Module):
    """Stands in for ParallelEngramEmbedding: rows come from the FITQ file's int8row table.

    The table can be SSD-backed with a host-RAM row cache or loaded into host
    RAM (``VLLM_ENGRAM_PLACEMENT=auto|ssd|ram``, ``VLLM_ENGRAM_ROW_CACHE_GIB``).
    A file without the int8row table can still use an external GGUF Q6_K table
    via ``FITQ_ENGRAM_TABLE``.
    """

    tp_size = dp_size = 1
    cpu_offload = packed_fp4 = False  # vLLM then calls lookup() directly, without its prefetch stream

    def __init__(self, layout, index: int, file=None):
        super().__init__()
        config = get_current_vllm_config()
        if config.parallel_config.tensor_parallel_size != 1 or config.parallel_config.data_parallel_size != 1:
            raise NotImplementedError("n-gram tables on the SSD: split over cards with --pipeline-parallel-size only")
        self.dim, self.n_hash_cols = layout.head_dim, layout.n_hash_cols
        self.part_n_hash_cols = self.n_hash_cols
        rows = layout.num_embeddings
        most = config.scheduler_config.max_num_batched_tokens * self.n_hash_cols
        layer_id = layout.layer_ids[index]
        name = f"{file.names['layers']}{layer_id}.engram.embed.weight" if file is not None else ""
        self.table = None
        if file is not None and name in file.tensors:
            kind = file.tensors[name].get("kind")
            if kind == "packedrow":
                raise NotImplementedError(f"{name}: 4-bit packedrow Engram tables are not supported")
            if kind == "int8row":
                from .engram import FitqInt8RowTable

                self.table = FitqInt8RowTable.from_model_file(file, name)
                if self.table.spec.rows != rows[index]:
                    raise ValueError(
                        f"{name}: table has {self.table.spec.rows} rows, model expects {rows[index]}"
                    )
                if self.table.spec.row_bytes != self.dim:
                    raise ValueError(
                        f"{name}: table row has {self.table.spec.row_bytes} values, model expects {self.dim}"
                    )
                device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if torch.cuda.is_available()
                    else torch.device("cpu")
                )
                self.table.prepare(most, device)
        if self.table is None:
            path = os.environ.get("FITQ_ENGRAM_TABLE")
            if not path:
                raise ValueError(
                    "DeepSeek V4.1: the FITQ file has no int8row Engram table "
                    f"{name or 'for this layer'}; set VLLM_ENGRAM_PLACEMENT and provide a "
                    "FITQ file with int8row tables, or set FITQ_ENGRAM_TABLE to a GGUF Q6_K file"
                )
            self.table = Q6KTable(path, sum(rows[:index]), rows[index], most)
            if self.table.total != sum(rows):
                raise ValueError(f"{path}: {self.table.total} rows, the model's tables have {sum(rows)}")

    def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False) -> None:
        if isinstance(self.table, Q6KTable):
            self.table.lookup(indices, out)
        else:
            self.table.lookup(indices, out, background=background)
