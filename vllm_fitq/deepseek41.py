# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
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
- The drafter (`mtp.*`, DSpark) can be stored unquantized in the target file or as a separate FITQ draft file with `mtp.*` records. The separate draft uses the same quant methods and mapping as the target.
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
from .engram import resolve_engram_prefetch
from .q6k_table import Q6KTable
from .quant import FitqConfig, FitqMoEMethod


class FitqDeepseekV41Config(FitqConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for DeepSeek V4.1."""

    def may_unpack(self, name: str) -> bool:
        return name.endswith((".attn.wo_a.weight", ".attn.indexer.wk.weight")) or super().may_unpack(name)  # vLLM never quantizes the second (small)

    def _draft_base(self, prefix: str):
        """Map a DSpark draft vLLM prefix to its `mtp.{stage}.*` record base and leaf."""
        if prefix == "model.main_proj" or prefix.endswith(".main_proj"):
            return "mtp.0.", "main_proj"
        m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", prefix)
        if m is None:
            return None
        n = int(m[1])
        base_layers = int(getattr(self, "num_hidden_layers", 0) or 0)
        if base_layers <= 0 or n < base_layers:
            return None
        inner = m[2]
        head, _, leaf = inner.rpartition(".")
        return f"mtp.{n - base_layers}." + (head + "." if head else ""), leaf

    def _base(self, prefix: str):
        if getattr(self, "is_draft_file", False):
            return self._draft_base(prefix)
        return super()._base(prefix)

    def _records(self, prefix: str) -> list[str]:
        if not getattr(self, "is_draft_file", False):
            return super()._records(prefix)
        at = self._base(prefix)
        if at is None:
            return []
        base, leaf = at
        if base.endswith("ffn.shared_experts."):
            if leaf == "gate_up_proj":
                return [f"{base}w1.weight", f"{base}w3.weight"]
            if leaf == "down_proj":
                return [f"{base}w2.weight"]
        if base.endswith("attn.") and leaf == "fused_wqa_wkv":
            return [f"{base}wq_a.weight", f"{base}wkv.weight"]
        return [f"{base}{leaf}.weight"]

    def get_quant_method(self, layer, prefix):
        if getattr(self, "is_draft_file", False):
            if isinstance(layer, RoutedExperts):
                at = self._base(f"{prefix}.x")
                if at is None:
                    return None
                base = at[0].rstrip(".").removesuffix(".routed_experts")
                if f"{base}.0.gate_up" in self.file.tensors:
                    return FitqMoEMethod(self.file, base, layer.moe_config)
                return None
            if prefix.endswith(".attn.wo_a"):
                return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
            return super().get_quant_method(layer, prefix)
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
        if m and int(m[1]) >= self._decoder_layers():  # the drafter's layers are numbered after the model's
            if isinstance(layer, RoutedExperts):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        return UnquantizedLinearMethod() if prefix.endswith(".attn.wo_a") else super().get_quant_method(layer, prefix)

    def _install_table(self):
        if getattr(self, "is_draft_file", False):
            from .ds_kv import install_ds_kv_shim
            from .dspark import install_dspark_shim

            install_dspark_shim()
            install_ds_kv_shim()
            return
        # vLLM keeps this model's renaming rules on the instance, so it cannot hand them to us before building it.
        from vllm.models.deepseek_v41.nvidia.model import _make_deepseek_v4_weights_mapper

        self.apply_vllm_mapper(_make_deepseek_v4_weights_mapper("fp4"))
        from .ds_kv import install_ds_kv_shim
        from .dspark import install_dspark_shim

        install_dspark_shim()
        install_ds_kv_shim()
        disable_decoder_replay_at_stage_cut()
        from .engram_lookahead import install_model_state_hooks

        install_model_state_hooks()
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


def disable_decoder_replay_at_stage_cut():
    """Do not enable bounded SWA decoder replay when a stage starts at/after its cut.

    vLLM enables ``decoder_replay_layers`` when one rank owns the last KV source
    layer and every layer after it.  For a stage whose ``start_layer`` equals that
    cut (DeepSeek-V4.1 TP2xPP2 partition ``20,20`` on the second stage), the
    pre-replay range ``range(start_layer, decoder_replay_start)`` is empty and
    ``_run_layers`` asserts during the profile run.  Replay is an eager-prefill
    shortcut; running those layers on the full batch preserves outputs.  This
    is the same stage-boundary rule as upstream vLLM PR #72986, implemented as
    a plugin shim because the plugin runs on a pinned vLLM build.
    """
    from vllm.models.deepseek_v41.nvidia import model as ds

    stock = getattr(ds.DeepseekV4Model, "_decoder_replay_supported", None)
    if stock is None or getattr(stock, "_fitq_stage_cut_guard", False):
        return

    @functools.wraps(stock)
    def supported(self, vllm_config, cut):
        if self.start_layer >= cut:
            logger = getattr(ds, "logger", None)
            if logger is not None:
                logger.warning_once(
                    "Decoder SWA bounded replay is off: pipeline stage starts at layer %d, at or after the last KV source layer %d.",
                    self.start_layer,
                    cut,
                )
            return False
        return stock(self, vllm_config, cut)

    supported._fitq_stage_cut_guard = True
    ds.DeepseekV4Model._decoder_replay_supported = supported


def use_stored_head():
    """vLLM builds this model's output head without a quantization config. Give it ours: half the bytes to read for every token."""
    from vllm.models.deepseek_v41.nvidia import model as ds

    if getattr(ds.ParallelLMHead, "_fitq_stored_head", False):
        return
    stock = ds.ParallelLMHead

    class Head(stock):
        _fitq_stored_head = True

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

    if getattr(ds.DeepseekV4Model.__init__, "_fitq_relay_guard", False):
        return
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

        def configure(self, attention, vllm_config):
            super().configure(attention, vllm_config)
            if getattr(attention, "kv_cache_torch_dtype", None) == torch.bfloat16:
                self.main_row_bytes = 512 * 2  # plain BF16 rows, not packed uint8 records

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
            # Strict inequality: vLLM gives the previous stage an end_layer aux
            # slot, and DeepSeek can capture that same layer on the last stage.
            validate_dspark_last_stage(start, self.config.dspark_target_layer_ids)
            self.supports_aux_hidden_states_over_pp = True

    init._fitq_relay_guard = True
    ds.DeepseekV4Model.__init__ = init


class EngramOnDisk(nn.Module):
    """ParallelEngramEmbedding backed by local rows of a FITQ int8row table.

    Head ranges and local IDs mirror vLLM's ``ParallelEngramEmbedding``
    (``vllm/models/deepseek_v41/common/engram.py``, Apache-2.0, Copyright
    contributors to the vLLM project).  ``lookup`` only reads this rank's
    heads; ``Engram.embed`` and the Ampere column gather perform the subsequent
    gathering.  The SSD row cache is an
    aggregate per-table budget across TP ranks
    (``VLLM_ENGRAM_ROW_CACHE_GIB``, 14 GiB when unset).  The external Q6_K
    fallback remains TP=1-only until it has equivalent row-range sharding.

    ``cpu_offload`` is the upstream Engram switch for its prefetch stream:
    true lets ``Engram.prepare_embeddings`` enqueue each layer's lookup on a
    side stream and wait only at that layer, overlapping both Engram fetches
    with decoder compute.  ``VLLM_ENGRAM_PREFETCH`` overrides it; unset is
    automatic (enabled when CUDA is available, off on CPU tests).
    """

    packed_fp4 = False
    _packed = None  # no huge-page host allocation to collapse

    def __init__(self, layout, index: int, file=None):
        super().__init__()
        config = get_current_vllm_config()
        self.cpu_offload = resolve_engram_prefetch()
        self.tp_size = int(config.parallel_config.tensor_parallel_size)
        self.dp_size = int(config.parallel_config.data_parallel_size)
        if self.tp_size < 1:
            raise ValueError(f"invalid tensor_parallel_size {self.tp_size}")
        if self.dp_size != 1:
            raise NotImplementedError("n-gram tables on the SSD: data parallelism is not supported")

        self.dim, self.n_hash_cols = layout.head_dim, layout.n_hash_cols
        self.layer_hash_index = int(index)
        self.layer_id = int(layout.layer_ids[index])
        self.part_n_hash_cols = -(-self.n_hash_cols // self.tp_size)
        if (self.tp_size - 1) * self.part_n_hash_cols >= self.n_hash_cols:
            raise NotImplementedError(
                f"Engram sharding leaves ranks without hash heads: {self.n_hash_cols} heads over {self.tp_size} shards"
            )
        if self.tp_size == 1:
            rank = 0
        else:
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
        if not 0 <= rank < self.tp_size:
            raise ValueError(f"invalid TP rank {rank} for TP={self.tp_size}")

        head_sizes = tuple(size for order in layout.primes[index] for size in order)
        if len(head_sizes) != self.n_hash_cols:
            raise ValueError(f"Engram layout has {len(head_sizes)} head sizes, expected {self.n_hash_cols}")
        self.head_start = rank * self.part_n_hash_cols
        head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        self.vocab_start_idx = sum(head_sizes[:self.head_start])
        self.vocab_end_idx = sum(head_sizes[:head_end])
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx

        rows = layout.num_embeddings
        self.num_embeddings = rows[index]
        if sum(head_sizes) > rows[index]:
            raise ValueError(f"Engram head sizes total {sum(head_sizes)}, table has only {rows[index]} rows")
        most = config.scheduler_config.max_num_batched_tokens * self.part_n_hash_cols
        layer_id = layout.layer_ids[index]
        name = f"{file.names['layers']}{layer_id}.engram.embed.weight" if file is not None else ""
        self.table = None
        if file is not None and name in file.tensors:
            kind = file.tensors[name].get("kind")
            if kind == "packedrow":
                raise NotImplementedError(f"{name}: 4-bit packedrow Engram tables are not supported")
            if kind == "int8row":
                from .engram import FitqInt8RowTable

                self.table = FitqInt8RowTable.from_model_file(
                    file,
                    name,
                    row_range=(self.vocab_start_idx, self.vocab_end_idx),
                )
                if self.table.spec.full_rows != rows[index]:
                    raise ValueError(
                        f"{name}: table has {self.table.spec.full_rows} rows, model expects {rows[index]}"
                    )
                if self.table.spec.rows != self.part_num_embeddings:
                    raise ValueError(
                        f"{name}: local range has {self.table.spec.rows} rows, model expects {self.part_num_embeddings}"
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
                if hasattr(self.table, "scale_warm_on_open"):
                    from .engram_lookahead import resolve_warm_l1_scales

                    self.table.layer_id = self.layer_id
                    try:
                        first_layer = min(int(x) for x in layout.layer_ids)
                    except Exception:  # noqa: BLE001 - unusual layout; warm only if it matches
                        first_layer = self.layer_id
                    self.table.scale_warm_on_open = bool(
                        resolve_warm_l1_scales() and self.layer_id == first_layer
                    )
        if self.table is None:
            if self.tp_size != 1:
                raise NotImplementedError(
                    "DeepSeek V4.1 Q6_K Engram fallback does not support tensor parallelism; "
                    "provide int8row tables or implement Q6_K row-range sharding"
                )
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

    def collapse_huge_pages(self) -> None:
        """Compatibility no-op: this adapter has no huge-page allocation."""
        return None

    def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False) -> None:
        if isinstance(self.table, Q6KTable):
            self.table.lookup(indices, out)
            return
        if self.tp_size == 1:
            self.table.lookup(indices, out, background=background)
            return
        head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        global_ids = indices[:, self.head_start:head_end]
        owned = (global_ids >= self.vocab_start_idx) & (global_ids < self.vocab_end_idx)
        # Preserve DEAD_ID and IDs owned by other heads as local -1.  Subtracting
        # vocab_start first could turn global -1 into a different negative ID and
        # abort the row reader instead of producing a zero row.
        local = torch.where(owned, global_ids - self.vocab_start_idx, torch.full_like(global_ids, -1))
        if pad := self.part_n_hash_cols - local.shape[1]:
            local = nn.functional.pad(local, (0, pad), value=-1)
        self.table.lookup(local, out, background=background)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Look up local heads and gather them for direct callers."""
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, self.dim),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        if self.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_gather

            out = tensor_model_parallel_all_gather(out, dim=1)
        return out[:, :self.n_hash_cols]
