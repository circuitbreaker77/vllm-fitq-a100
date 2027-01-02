# SPDX-License-Identifier: Apache-2.0
"""FITQ quantization config and linear / embedding / output-head methods for vLLM."""
import math
import os
import pathlib
import re
import struct
from functools import cache
from itertools import accumulate

import torch
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from .fitqfile import CODES, SCALES, FitqFile
from .tp import MatrixShard, align_up, balanced_bounds, plan_linear, quads

MATRIX = ("packed", "plain8")
MAX_ROWS = 4096  # rows per kernel call
SMALL = 2 << 20  # weights of a layer up to which bf16 is faster than FITQ: three launches take longer than reading the extra bytes
small: set[str] = set()  # the matrices of such layers. Not in the config: vLLM gives a drafter a copy of it


@cache
def ops():
    torch.ops.load_library(str(pathlib.Path(__file__).with_name("_fitqk.so")))
    return torch.ops._fitqk


def large_batch_shape(widths: list[int], k: int, rows: int, sms: int) -> tuple[int, int]:
    """Mirror of kernels/large_shape.h choose_large_shape (C++ is authoritative at runtime).

    Returns ``(row_tile, width_multiplier)``: (64,1), (128,1) or (128,2).  The
    narrow/short-K gates and the 1.8 broad penalty keep the 128x256 shape from
    being chosen for short-K or narrow layers on 74-SM SM80 parts.  Kept in
    Python so the CPU test suite can lock the expected fallback choices.
    """
    sms = max(int(sms), 1)
    blocks128 = sum((int(n) + 127) // 128 for n in widths)
    blocks256 = sum((int(n) + 255) // 256 for n in widths)
    min_n = min((int(n) for n in widths), default=0)

    def cost(row_tile: int, blocks: int, round_cost: float) -> float:
        row_blocks = (int(rows) + row_tile - 1) // row_tile
        rounds = blocks * row_blocks / sms
        return round_cost * (1.0 if rounds <= 1.0 else rounds + 0.5)

    few = cost(64, blocks128, 0.5)
    base = cost(128, blocks128, 1.0)
    broad_ok = int(k) >= 2048 and min_n >= 2048 and blocks256 > 0
    broad = cost(128, blocks256, 1.8) if broad_ok else float("inf")
    if broad < base and broad < few:
        return 128, 2
    if base <= few:
        return 128, 1
    return 64, 1


def _graph_capturing() -> bool:
    return bool(torch.cuda.is_current_stream_capturing())


def _can_bypass_custom_op(x: torch.Tensor) -> bool:
    """True for eager calls where the raw _fitqk op is safe; compile/tracing/fake/capture keep the custom op."""
    if x.is_meta or getattr(x, "fake_mode", None) is not None:
        return False
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if callable(is_compiling) and is_compiling():
        return False
    jit = getattr(torch, "jit", None)
    is_tracing = getattr(jit, "is_tracing", None)
    if callable(is_tracing) and is_tracing():
        return False
    if x.is_cuda:
        try:
            if _graph_capturing():
                return False
        except Exception:
            # Unknown capture state on a CUDA tensor: prefer the graph-safe custom-op path.
            return False
    return True


def _linear_eager(x: torch.Tensor, weights: list[torch.Tensor], s_rows: list[torch.Tensor],
                  out_signs: list[torch.Tensor], sign_in: torch.Tensor, codes: list[int], units: list[float],
                  rot_outs: list[int], rot_in: int, order: list[int], width: int, blocks: bool = False) -> torch.Tensor:
    """Run the FITQ linear kernel without dispatching through the Python custom_op wrapper."""
    if x.shape[0] > MAX_ROWS:
        return torch.cat([_linear_eager(c.contiguous(), weights, s_rows, out_signs, sign_in, codes, units,
                                        rot_outs, rot_in, order, width, blocks) for c in x.split(MAX_ROWS)])
    if x.shape[0] == 0:
        return x.new_empty((0, width))
    x = x.contiguous()
    coded = [i for i, c in enumerate(codes) if c >= 0]
    pick = lambda values: [values[i] for i in coded]
    y = ops().linear(x, pick(weights), pick(s_rows), pick(out_signs), sign_in, pick(codes), pick(units),
                     pick(rot_outs), rot_in, 0, blocks)
    if order == list(range(len(coded))):
        return y
    outs = dict(zip(coded, y.split([s_rows[i].numel() for i in coded], -1)))
    # code -1: stored unquantized (bf16)
    return torch.cat([outs[i] if i in outs else torch.mm(x, weights[i].t()) for i in order], dim=-1)


ACTIVATIONS = {"silu": 0, "silu_clamp": 1, "silu_softcap": 2, "gelu_tanh": 3, "relu2_tanh": 4}  # numbering of kernels/experts.cu

# Prototype flags for the MoE small-M / eager-overhead microbenchmark (kernels/experts.cu).
EXPERT_FLAG_ROUTE_FUSION = 1   # one launch for FITQ 1.0 routing and input conversion
EXPERT_FLAG_SMALL_TILE = 2     # 8/16-row small tiles with 8-row mma_few groups
EXPERT_FLAG_ADAPTIVE_RELU2 = 4 # width-aware activation thread count for ReLU2 experts
EXPERT_FLAG_ALLOC_OUT = 8      # allocate the output internally instead of reusing caller out
EXPERT_FLAG_SMALL_LB4 = 16     # 4 blocks/SM launch bound on the 8/16-row small-tile kernel
EXPERT_FLAG_SMALL_M = EXPERT_FLAG_ROUTE_FUSION | EXPERT_FLAG_SMALL_TILE | EXPERT_FLAG_SMALL_LB4  # flags 19
MOE_SMALL_M_ENV = "VLLM_FITQ_MOE_SMALL_M"  # default off; boot-only gate for the exact small-tile arm
_MOE_SMALL_M_LOGGED = False  # one marker line per process when the gate is active
MOE_SMALL_M_MARKER = "FITQ MoE small-M arm enabled (VLLM_FITQ_MOE_SMALL_M=1, flags=19, guard excludes 9..15 tokens)"


def moe_small_m_enabled() -> bool:
    return os.environ.get(MOE_SMALL_M_ENV, "0") not in ("", "0", "false", "False")


def moe_small_m_eligible(tokens: int, blocks: bool) -> bool:
    """Shape guard for the flags-19 MoE arm (FITQ 1.0 only).

    Excludes 9..15 tokens: the synthetic shared-routing M=12 arm was -8.39 %
    slower in the decode shape bench while the uniform M=12 arm gained and
    M=1/6/16+ were non-regressing. Routing is only known on the GPU, so the
    graph-safe guard is on the token count.
    """
    return not blocks and (tokens <= 8 or tokens >= 16)


def experts_workspace_bytes(m: int, d: int, inner: int, topk: int, n: int, act: int = 0, blocks: bool = False,
                            flags: int = 0, act_warps: int = 0, slice_target: int = 0, rows_override: int = 0) -> int:
    """Bytes of scratch for the workspace-reusing expert path (kernels/experts.cu ExpertPlan)."""
    return int(ops().experts_workspace_bytes(int(m), int(d), int(inner), int(topk), int(n), int(act), bool(blocks),
                                              int(flags), int(act_warps), int(slice_target), int(rows_override)))


def experts_variant(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, table: torch.Tensor,
                    sign_in: torch.Tensor, rot_in: int, intermediate: int, act: int = 0, gate_limit: float = 0.0,
                    up_limit: float = 0.0, blocks: bool = False, flags: int = 0, act_warps: int = 0,
                    slice_target: int = 0, rows_override: int = 0, out: torch.Tensor | None = None,
                    workspace: torch.Tensor | None = None) -> torch.Tensor:
    """Prototype entry point for the MoE microbenchmark: caller-owned output and workspace buffers."""
    if out is None:
        raise ValueError("experts_variant needs a caller-owned out tensor")
    if workspace is None:
        raise ValueError("experts_variant needs a caller-owned workspace tensor")
    return ops().experts_variant(x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), table, sign_in,
                                 int(rot_in), int(intermediate), int(act), float(gate_limit), float(up_limit), bool(blocks),
                                 int(flags), int(act_warps), int(slice_target), int(rows_override), out, workspace)
KERNEL_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8", "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
                "fq3", "fq4p5", "fq5p5", "fq6")  # numbering of kernels/codec.cuh
SAME_CODES = {"fq3p5": "t3p5", "fq4": "t4", "fq5": "t5"}  # FITQ 2.0 kept these three


def code_of(rec) -> int:
    return KERNEL_CODES.index(SAME_CODES.get(rec["code"], rec["code"]) if rec["kind"] == "packed" else "plain8")


def _reject_context_parallel():
    config = get_current_vllm_config_or_none()
    parallel = getattr(config, "parallel_config", None)
    if any(getattr(parallel, name, 1) > 1 for name in ("decode_context_parallel_size", "prefill_context_parallel_size")):
        raise NotImplementedError("FITQ tensor parallelism does not support context parallelism")


def fits_kernels(file: FitqFile, name: str) -> bool:
    """FITQ 2.0: activations are scaled per 128 inputs, and matrices without an input rotation are not meant for int8 activations at all."""
    rec = file.tensors[name]
    return not file.block or (rec["rot_in"] > 1 and rec["shape"][1] % file.block == 0)


# One opaque op per group of matrices that share an input. torch.compile sees only its output shape, so the row
# count can stay symbolic; the kernel choice below runs on real sizes, and CUDA graphs replay without this Python.
@torch.library.custom_op("fitq::linear", mutates_args=())
def fitq_linear(x: torch.Tensor, weights: list[torch.Tensor], s_rows: list[torch.Tensor],
                out_signs: list[torch.Tensor], sign_in: torch.Tensor, codes: list[int], units: list[float],
                rot_outs: list[int], rot_in: int, order: list[int], width: int, blocks: bool = False) -> torch.Tensor:
    return _linear_eager(x, weights, s_rows, out_signs, sign_in, codes, units, rot_outs, rot_in, order, width, blocks)


@fitq_linear.register_fake
def _(x, weights, s_rows, out_signs, sign_in, codes, units, rot_outs, rot_in, order, width, blocks=False):
    return x.new_empty((x.shape[0], width))


@torch.library.custom_op("fitq::experts", mutates_args=())
def fitq_experts(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, pool: torch.Tensor,
                 table: torch.Tensor, sign_in: torch.Tensor, rot_in: int, intermediate: int, act: int = 0,
                 gate_limit: float = 0.0, up_limit: float = 0.0, blocks: bool = False) -> torch.Tensor:
    """All routed experts of one layer. `pool` holds the weights that the addresses in `table` point into."""
    if x.shape[0] > MAX_ROWS:
        return torch.cat([fitq_experts(a, b, c, pool, table, sign_in, rot_in, intermediate, act, gate_limit, up_limit, blocks)
                          for a, b, c in zip(x.split(MAX_ROWS), topk_ids.split(MAX_ROWS), topk_weights.split(MAX_ROWS))])
    if x.shape[0] == 0:
        return torch.empty_like(x)
    o = ops()
    if moe_small_m_enabled() and moe_small_m_eligible(x.shape[0], blocks):
        global _MOE_SMALL_M_LOGGED
        if not _MOE_SMALL_M_LOGGED:
            from vllm.logger import init_logger
            init_logger("vllm.fitq").info(MOE_SMALL_M_MARKER)
            _MOE_SMALL_M_LOGGED = True
        tokens = int(x.shape[0])
        topk = int(topk_ids.shape[1])
        n_experts = int(table.numel() // 12)
        ws_bytes = int(o.experts_workspace_bytes(tokens, int(x.shape[1]), int(intermediate), topk, n_experts,
                                                  int(act), bool(blocks), EXPERT_FLAG_SMALL_M, 0, 0, 0))
        workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=x.device)
        out = torch.empty_like(x)
        return o.experts_variant(x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), table, sign_in,
                                 int(rot_in), int(intermediate), int(act), float(gate_limit), float(up_limit),
                                 bool(blocks), EXPERT_FLAG_SMALL_M, 0, 0, 0, out, workspace)
    return o.experts(x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), table, sign_in, rot_in,
                     intermediate, act, gate_limit, up_limit, blocks)


@fitq_experts.register_fake
def _(x, topk_ids, topk_weights, pool, table, sign_in, rot_in, intermediate, act=0, gate_limit=0.0, up_limit=0.0, blocks=False):
    return torch.empty_like(x)


class FitqConfig(QuantizationConfig):
    def __init__(self):
        super().__init__()
        self.file: FitqFile | None = None
        self.edit = None  # FITQ_EDIT
        self.renamed: dict[str, str] = {}  # vLLM's name inside a decoder layer -> record name, where the two differ
        self.is_draft_file = False  # a separate drafter file: only mtp.*/drafter records, no decoder layers
        self.num_hidden_layers = 0  # draft layer prefixes count after this many target layers

    def get_name(self):
        return "fitq"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 80

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        # Some FITQ folders keep the original checkpoint's quantization block in config.json. It must not win.
        return "fitq" if user_quant == "fitq" else None

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        if self.file is None:
            self.file = FitqFile(model_name)
            from .edits import Edit

            self.edit = Edit.from_environment(self.file)
        text_cfg = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
        self.num_hidden_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
        if self.file is not None:
            layers_prefix = self.file.names.get("layers", "layers.")
            has_layers = any(
                n.startswith(layers_prefix) and r.get("kind") != "signs"
                for n, r in self.file.tensors.items()
            )
            has_draft = any(
                r.get("kind") != "signs" and (
                    r.get("role") in ("mtp", "mtp_experts", "drafter") or n.startswith("mtp.")
                )
                for n, r in self.file.tensors.items()
            )
            self.is_draft_file = bool(has_draft and not has_layers)
        if getattr(hf_config, "model_type", "").startswith("inkling2") and type(self) is FitqConfig:
            from .inkling import FitqInklingConfig

            self.__class__ = FitqInklingConfig
        elif getattr(hf_config, "model_type", "").startswith("deepseek_v41") and type(self) is FitqConfig:
            from .deepseek41 import FitqDeepseekV41Config

            self.__class__ = FitqDeepseekV41Config
        elif type(self) is FitqConfig and getattr(hf_config and hf_config.get_text_config(), "model_type", "") in ("mistral5", "mistral5_mtp"):
            from .mistral5 import FitqMistral5Config

            self.__class__ = FitqMistral5Config
            return self.maybe_update_config(model_name, hf_config, revision)
        elif type(self) is FitqConfig and getattr(hf_config and hf_config.get_text_config(), "model_type", "") == "glm5_next_text":
            from .glm5next import FitqGlm5NextConfig

            self.__class__ = FitqGlm5NextConfig
        elif type(self) is FitqConfig and getattr(hf_config and hf_config.get_text_config(), "model_type", "") == "hy_v4_flash":
            from .hy4flash import FitqHy4FlashConfig

            self.__class__ = FitqHy4FlashConfig
        self._install_table()

    def __setstate__(self, state):  # unpickled in the process that builds the model
        self.__dict__.update(state)
        if self.file is not None:
            self._install_table()

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        """vLLM calls this with the model's renaming rules before building it (Muse: self_attn.gate_proj -> output_gate_proj)."""
        start = self.file.names["layers"]
        for name, rec in self.file.tensors.items():
            if name.startswith(start) and rec["kind"] in (*MATRIX, "exact") and ".experts." not in name:
                new = hf_to_vllm_mapper.map_name(name)
                m = new and re.search(r"(?:^|\.)layers\.(\d+\..+)$", new)
                if m and m[1] != name[len(start):]:
                    self.renamed[m[1]] = name

    def may_unpack(self, name: str) -> bool:
        """Matrices whose layer vLLM builds unquantized whatever the config says."""
        # Qwen4's mixers; the image and audio towers (_base); what get_quant_method hands back to vLLM.
        return "hyper_connection" in name or self.file.tensors[name].get("role") in ("vision", "audio") or name in small or not fits_kernels(self.file, name)

    def _install_table(self):
        if any(".ngram_embedding.shard_" in n for n in self.file.tensors):
            from .qwen4_table import install

            install()

    def _base(self, prefix: str) -> tuple[str, str] | None:
        """(checkpoint module path with trailing dot, last component) for a vLLM layer name."""
        if "vision" in prefix or "visual" in prefix or "audio" in prefix:
            return None
        head, _, leaf = prefix.rpartition(".")
        m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", prefix)
        mtp = re.search(r"(?:^|\.)mtp\.(.*)$", head + ".")
        if mtp:  # vLLM numbers drafting layers after the decoder layers, the file from 0
            rest = mtp[1]
            if m:
                n = int(m[1])
                first = min(n, self._decoder_layers())
                rest = f"layers.{n - first}." + (m[2].rpartition(".")[0] + "." if "." in m[2] else "")
            return "mtp." + rest, leaf
        if m is None:
            return None
        inner = m[2].rpartition(".")[0]
        return f"{self.file.names['layers']}{m[1]}." + (inner + "." if inner else ""), leaf

    def _decoder_layers(self) -> int:
        start = self.file.names["layers"]
        return 1 + max(int(n[len(start):].split(".")[0]) for n in self.file.tensors if n.startswith(start))

    def _records(self, prefix: str) -> list[str]:
        """Checkpoint record names behind one vLLM linear layer, in output order."""
        at = self._base(prefix)
        if at is None:
            return []
        base, leaf = at
        names = [f"{base}{p}.weight" for p in self.packed_modules_mapping.get(leaf, [leaf])]
        start = self.file.names["layers"]
        if base.startswith(start):
            names = [n if n in self.file.tensors else self.renamed.get(n[len(start):], n) for n in names]
        k = f"{base}k_proj.weight"
        # Layers whose K and V share one matrix ship k_proj only.
        return [k if n.endswith(".v_proj.weight") and n not in self.file.tensors else n for n in names]

    def _embedding_method(self, layer):
        """Keep an int8row embedding as uint8 rows plus fp16 scales (half the bytes of bf16)."""
        name = self.file.names.get("embedding")
        rec = self.file.tensors.get(name)
        if rec is None or rec.get("kind") != "int8row":
            return None
        shape = rec.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) != 2:
            return None
        rows, dim = int(shape[0]), int(shape[1])
        if getattr(layer, "num_added_embeddings", 0) != 0:
            return None
        if getattr(layer, "org_vocab_size", None) != rows or getattr(layer, "embedding_dim", None) != dim:
            return None
        shard = getattr(layer, "shard_indices", None)
        if shard is None or not 0 <= shard.org_vocab_start_index < shard.org_vocab_end_index <= rows:
            return None
        return FitqEmbeddingMethod(self.file, name)

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            base = self._base(f"{prefix}.x")[0].rstrip(".").removesuffix(".routed_experts")
            if self.file.tensors.get(f"{base}.down_proj", {}).get("kind") == "exact":
                return None  # all experts of the layer unquantized in one block (a drafter's): vLLM's own method
            if f"{base}.0.gate_up" not in self.file.tensors:
                raise ValueError(f"{prefix}: no experts named {base}.0.gate_up in the file")
            return FitqMoEMethod(self.file, base, layer.moe_config)
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead):
            return self._embedding_method(layer)
        if isinstance(layer, ParallelLMHead):
            names = [self.file.names["head"]]
        elif isinstance(layer, LinearBase):
            names = self._records(prefix)
            extra = [n for n in names[:1] if n.endswith("q_proj.weight")]
            if extra and len(getattr(layer, "output_sizes", ())) == len(names) + 1:
                # Qwen4: the sparse-attention indexer projection rides in the same layer.
                names.append(extra[0].removesuffix("q_proj.weight") + "indexer.index_qk_proj.weight")
        else:
            return None
        found = [self.file.tensors.get(n, {}).get("kind") for n in names]
        if not set(found) & set(MATRIX):
            # stored unquantized: vLLM's own layer handles it
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if not set(found) <= {*MATRIX, "exact"}:
            raise NotImplementedError(f"{prefix}: cannot fuse {dict(zip(names, found))}")
        if not all(fits_kernels(self.file, n) for n, kind in zip(names, found) if kind in MATRIX):
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        # FITQ 2.0 files pack everything, also what 1.0 files leave unpacked, like Qwen4's shared experts.
        if self.file.block and isinstance(layer, LinearBase) and not isinstance(layer, ParallelLMHead) and sum(math.prod(self.file.tensors[n]["shape"]) for n in set(names)) <= SMALL:
            small.update(names)
            return UnquantizedLinearMethod()
        return FitqLinearMethod(self.file, names)


class FitqEmbeddingMethod(QuantizeMethodBase):
    """A stored ``int8row`` embedding: ``(uint8 - 128) * fp16_scale`` per row.

    The file already holds one uint8 value and one fp16 scale per embedding
    row.  Keeping that representation on the card halves the embedding bytes
    against bf16 (0.6165 GiB -> 0.3084 GiB per TP2 rank for the 1214 file) and
    reads only this rank's vocabulary rows.  ``embedding()`` decodes the
    looked-up rows with the same float32 arithmetic as ``FitqFile.plain``,
    then casts to bfloat16; a decoded row is therefore identical to the old
    dequantize-at-load bf16 weight.
    """

    supports_pre_processed_weights = False

    def __init__(self, file: FitqFile, name: str):
        super().__init__()
        self.file, self.name = file, name
        self.names = [name]

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size,
                       output_size, params_dtype, **extra_weight_attrs):
        rec = self.file.tensors[self.name]
        rows_full, dim = int(rec["shape"][0]), int(rec["shape"][1])
        if int(input_size_per_partition) != dim:
            raise ValueError(f"{self.name}: file dim {dim}, vLLM expects {input_size_per_partition}")
        if getattr(layer, "num_added_embeddings", 0) != 0:
            raise NotImplementedError(f"{self.name}: added embeddings are not supported by FitqEmbeddingMethod")
        shard = layer.shard_indices
        start, end = int(shard.org_vocab_start_index), int(shard.org_vocab_end_index)
        if not 0 <= start < end <= rows_full:
            raise ValueError(
                f"{self.name}: local rows {start}:{end} are outside the stored table ({rows_full} rows)"
            )
        layer.fitq_embedding_row_start = start
        layer.fitq_embedding_row_end = end
        layer.register_parameter(
            "weight_u8",
            nn.Parameter(torch.empty((end - start, dim), dtype=torch.uint8), requires_grad=False),
        )
        layer.register_parameter(
            "row_scale",
            nn.Parameter(torch.empty((end - start,), dtype=torch.float16), requires_grad=False),
        )

    def load(self, layer):
        rec = self.file.tensors[self.name]
        rows_full, dim = int(rec["shape"][0]), int(rec["shape"][1])
        start, end = int(layer.fitq_embedding_row_start), int(layer.fitq_embedding_row_end)
        data = self.file.record_part(self.name, rec, "u8", torch.uint8, (rows_full, dim))[start:end]
        scale = self.file.part(self.name, "scale", torch.float16, (rows_full,))[start:end]
        layer.weight_u8.data.copy_(data.to(layer.weight_u8.device, copy=True))
        layer.row_scale.data.copy_(scale.to(layer.row_scale.device, copy=True))

    def embedding(self, layer, input_):
        ids = input_.long()
        rows = layer.weight_u8[ids]
        values = (rows.to(torch.float32) - 128.0) * layer.row_scale[ids].to(torch.float32).unsqueeze(-1)
        return values.to(torch.bfloat16)

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError("FitqEmbeddingMethod is an embedding method; use embedding()")

    def process_weights_after_loading(self, layer):
        return None


class FitqMatrix(nn.Module):
    """One stored matrix, in the file's rotated basis."""

    def __init__(self, file: FitqFile, name: str, shard: MatrixShard | None = None):
        super().__init__()
        self.shard = shard
        if shard is not None:
            self._init_sharded(file, name, shard)
            return
        rec = file.tensors[name]
        self.name, self.sign_name = name, rec.get("sign_in")
        self.n, self.k = rec["shape"]
        if rec["kind"] == "exact":
            self.code, self.unit, self.rot_in, self.rot_out, self._parts = -1, 1.0, 1, 1, {}
            for attr in ("sign_in", "out_signs", "s_row"):
                self.register_buffer(attr, torch.empty(0, dtype=torch.int32), persistent=False)
            self.weight_q = nn.Parameter(torch.empty((self.n, self.k), dtype=torch.bfloat16), requires_grad=False)
            return
        self.rot_in, self.rot_out = rec["rot_in"], rec["rot_out"]
        if self.rot_in > 32768 or self.rot_out > 128:
            raise NotImplementedError(f"{name}: rotation {self.rot_in}/{self.rot_out} not supported by the kernels")
        packed = rec["kind"] == "packed"
        self.code = code_of(rec)
        self.unit = float(rec["unit"]) if packed else 1.0
        self._parts = {
            "weight_q": (name, "streams", torch.int32, (self.n // 16, self.k // 16, CODES[rec["code"]]))
            if packed
            else (name, "u8", torch.uint8, (self.n, self.k)),
            "s_row": (name, "s_row", SCALES[file.version], (self.n,)),
        }
        if self.rot_in > 1:
            self._parts["sign_in"] = (self.sign_name, "bits", torch.int32, ((self.k + 31) // 32,))
        if self.rot_out > 1:
            self._parts["out_signs"] = (name, "out_signs", torch.int32, ((self.n + 31) // 32,))
        self.masked = "mask" in rec["parts"]
        for attr in ("sign_in", "out_signs"):  # empty when that side has no rotation
            self.register_buffer(attr, torch.empty(0, dtype=torch.int32), persistent=False)
        for attr, (_, _, dtype, shape) in self._parts.items():
            self._buffers.pop(attr, None)
            if attr == "weight_q":
                q = -(-self.k // 64)
                shape = (self.n // 16, q, shape[2], 4) if packed else (self.n, q * 64)
            elif attr == "out_signs" and self.masked:
                shape = (2 * shape[0],)  # the kernels expect the outputs that are off behind the signs
            setattr(self, attr, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def _init_sharded(self, file: FitqFile, name: str, shard: MatrixShard):
        rec = file.tensors[name]
        self.name, self.sign_name = name, rec.get("sign_in")
        self.n, self.k = shard.n, shard.k
        self._parts = {}
        if rec["kind"] == "exact":
            self.code, self.unit, self.rot_in, self.rot_out = -1, 1.0, 1, 1
            for attr in ("sign_in", "out_signs", "s_row"):
                self.register_buffer(attr, torch.empty(0, dtype=torch.int32), persistent=False)
            self.weight_q = nn.Parameter(torch.empty(shard.weight_shape(), dtype=shard.weight_dtype()), requires_grad=False)
            return
        self.rot_in, self.rot_out = rec["rot_in"], rec["rot_out"]
        if self.rot_in > 32768 or self.rot_out > 128:
            raise NotImplementedError(f"{name}: rotation {self.rot_in}/{self.rot_out} not supported by the kernels")
        self.code = code_of(rec)
        self.unit = float(rec["unit"]) if rec["kind"] == "packed" else 1.0
        self.weight_q = nn.Parameter(torch.empty(shard.weight_shape(), dtype=shard.weight_dtype()), requires_grad=False)
        self.s_row = nn.Parameter(torch.empty(shard.n, dtype=SCALES[file.version]), requires_grad=False)
        for attr in ("sign_in", "out_signs"):  # empty when that side has no rotation, as in the TP=1 path
            self.register_buffer(attr, torch.empty(0, dtype=torch.int32), persistent=False)
        if self.rot_in > 1:
            self._buffers.pop("sign_in")
            self.sign_in = nn.Parameter(torch.empty((shard.k + 31) // 32, dtype=torch.int32), requires_grad=False)
        if shard.has_out_signs:
            self._buffers.pop("out_signs")
            self.out_signs = nn.Parameter(torch.empty((shard.n + 31) // 32, dtype=torch.int32), requires_grad=False)

    def load(self, file: FitqFile):
        if self.shard is not None:
            for attr, value in self.shard.load().items():
                target = getattr(self, attr).data
                target.copy_(value)
            return
        if self.code < 0:
            self.weight_q.data.copy_(file.plain(self.name, self.weight_q.device, torch.bfloat16))
        for attr, (name, part, dtype, shape) in self._parts.items():
            to = getattr(self, attr).data
            if part == "streams":
                to.copy_(quads(file.streams(name, to.device)))
            elif part == "u8":
                to.copy_(quads(file.on_card(name, part, dtype, shape, to.device)))
            elif part == "out_signs" and self.masked:
                to.copy_(torch.cat([file.part(name, part, dtype, shape), file.off_bits(name)]))
            else:
                to.copy_(file.s_row(name) if part == "s_row" else file.part(name, part, dtype, shape))


class FitqLinearMethod(LinearMethodBase):
    def __init__(self, file: FitqFile, names: list[str]):
        self.file, self.names = file, names

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **kwargs):
        tp_size, tp_rank = getattr(layer, "tp_size", 1), getattr(layer, "tp_rank", 0)
        self.tp_size = tp_size
        if tp_size not in (1, 2, 4) or not 0 <= tp_rank < tp_size:
            raise NotImplementedError(f"FITQ tensor parallelism supports TP=1, 2 or 4, not TP={tp_size}/rank={tp_rank}")
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ needs --dtype bfloat16, not {params_dtype}")
        if tp_size == 1:
            self.mode = "single"
            shapes = [tuple(self.file.tensors[n]["shape"]) for n in self.names]
            # vLLM may split one stored matrix further (q, k, v inside in_proj_qkv): every stored edge must be one of its edges.
            stored, wanted = list(accumulate(s[0] for s in shapes)), list(accumulate(output_partition_sizes))
            if stored[-1] != wanted[-1] or not set(stored) <= set(wanted) or any(s[1] != input_size for s in shapes):
                raise ValueError(f"{self.names}: file shapes {shapes}, vLLM expects {output_partition_sizes} x {input_size}")
            unique = list(dict.fromkeys(self.names))
            layer.fitq = nn.ModuleList([FitqMatrix(self.file, n) for n in unique])
            self.order = [unique.index(n) for n in self.names]
        else:
            _reject_context_parallel()
            if isinstance(layer, ParallelLMHead) and (
                    getattr(layer, "num_added_embeddings", 0)
                    or layer.org_vocab_size != layer.org_vocab_size_padded
                    or layer.num_embeddings_padded != layer.org_vocab_size_padded):
                raise NotImplementedError("FITQ TP heads need an unpadded vocabulary without added tokens")
            if not isinstance(layer, ParallelLMHead) and getattr(layer, "padding_size", 0):
                raise NotImplementedError("FITQ TP does not support padded merged outputs")
            self.mode, shards = plan_linear(self.file, self.names, tp_rank, tp_size, input_size_per_partition,
                                            output_partition_sizes, input_size, output_size)
            unique: list[tuple[str, MatrixShard]] = []
            indices: dict[tuple, int] = {}
            self.order = []
            for name, shard in zip(self.names, shards):
                key = (name, shard.rows, shard.cols, shard.row_rotations)
                if key not in indices:
                    indices[key] = len(unique)
                    unique.append((name, shard))
                self.order.append(indices[key])
            layer.fitq = nn.ModuleList([FitqMatrix(self.file, n, shard) for n, shard in unique])
        self.lead = next(i for i, m in enumerate(layer.fitq) if m.code >= 0)  # carries the shared input signs
        coded = [m for m in layer.fitq if m.code >= 0]
        if len({(m.sign_name, m.rot_in) for m in coded}) != 1:
            raise NotImplementedError(f"{self.names}: fused matrices must share one input rotation")
        self.args = ([m.code for m in layer.fitq], [m.unit for m in layer.fitq], [m.rot_out for m in layer.fitq],
                     coded[0].rot_in, self.order, sum(layer.fitq[i].n for i in self.order), self.file.block > 0)

    def tie_weights(self, layer, embed_tokens):
        return layer  # the file stores the output head as its own matrix

    def load(self, layer):
        for m in layer.fitq:
            m.load(self.file)

    def apply(self, layer, x, bias=None):
        ms = layer.fitq
        x_2d = x.reshape(-1, x.shape[-1])
        args = (x_2d, [m.weight_q for m in ms], [m.s_row for m in ms], [m.out_signs for m in ms],
                ms[self.lead].sign_in, *self.args)
        # Eager calls skip the Python custom_op wrapper; compile/tracing/fake and CUDA-graph
        # capture keep the custom op so its schema/fake and graph semantics are preserved.
        out = _linear_eager(*args) if _can_bypass_custom_op(x_2d) else fitq_linear(*args)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


class FitqMoEMethod(FusedMoEMethodBase):
    """Routed experts on one fused kernel; TP>1 returns partials for vLLM to reduce."""

    ALIGN = 512

    def __init__(self, file: FitqFile, base: str, moe):
        super().__init__(moe)
        parallel = moe.moe_parallel_config
        self.tp_size, self.tp_rank = parallel.tp_size, getattr(parallel, "tp_rank", 0)
        if self.tp_size not in (1, 2, 4) or not 0 <= self.tp_rank < self.tp_size:
            raise NotImplementedError(f"FITQ MoE tensor parallelism supports TP=1, 2 or 4, not {self.tp_size}")
        other = {name: getattr(parallel, name, 1) for name in ("ep_size", "dp_size", "pcp_size", "sp_size")}
        if any(size != 1 for size in other.values()) or getattr(parallel, "use_ep", False):
            raise NotImplementedError(f"FITQ MoE supports TP with PP only, not {other}")
        if self.tp_size > 1:
            _reject_context_parallel()
        self._shards: dict[str, MatrixShard] = {}
        kind = {"swish": "silu", "clamped_relu2_no_mul": "relu2_tanh"}.get(moe.activation.value, moe.activation.value)
        if moe.has_bias or kind not in ("silu", "gelu_tanh", "relu2_tanh") or (moe.swiglu_limit and kind != "silu"):
            raise NotImplementedError(f"{base}: only experts with a SiLU or tanh-GELU gate, or a tanh-limited squared ReLU, and no bias are supported")
        # (kind, gate limit, up limit); a model with another gate sets this after construction
        self.act = (kind, 0.0, 0.0)
        if moe.swiglu_limit:
            self.act = ("silu_clamp", float(moe.swiglu_limit), float(moe.swiglu_limit))
        elif kind == "relu2_tanh":
            self.act = (kind, 0.0, float(moe.activation_clamped_relu2_limit))
        self.parts = 1 if kind == "relu2_tanh" else 2  # what `gate_up` holds: gate and up, or up alone
        self.file, self.base = file, base
        self.names = [f"{base}.{e}.{part}" for e in range(moe.num_experts) for part in ("gate_up", "down")]

    def _sign_in_bytes(self, name: str) -> bytes | None:
        """Local down-matrix input signs, or None for gate_up.

        The MoE kernel converts the layer input once with `layer.fitq_sign_in`;
        a gate_up matrix's per-expert sign_in bytes are never read. Down
        matrices are read by `activate`, so store them only when nonempty;
        identical down signs share one pool copy.
        """
        if name.endswith("gate_up"):
            return None
        if self.tp_size > 1:
            shard = self._shards[name]
            if shard.rot_in <= 1:
                return None
            c0, c1 = shard.cols
            view = self.file.part(shard.rec["sign_in"], "bits", torch.int32, ((shard.full_k + 31) // 32,))
            view = view[c0 // 32:c1 // 32].contiguous()
        else:
            rec = self.file.tensors[name]
            if rec["rot_in"] <= 1:
                return None
            view = self.file.part(rec["sign_in"], "bits", torch.int32, ((rec["shape"][1] + 31) // 32,))
        return bytes(view.view(torch.uint8).reshape(-1).tolist())

    def _sign_plan(self) -> None:
        if hasattr(self, "_sign_stored"):
            return
        self._sign_keys: dict[str, bytes | None] = {}
        self._sign_stored: dict[str, bool] = {}
        seen: set[bytes] = set()
        for name in self.names:
            key = self._sign_in_bytes(name)
            self._sign_keys[name] = key
            store = key is not None and key not in seen
            if store:
                seen.add(key)
            self._sign_stored[name] = store

    def _layout(self, name: str) -> list[tuple[str, str, int]]:
        """(record, part, bytes) of the four buffers the kernel wants: weights, row scales, input signs, output signs. Row scales: 0 bytes here,
        they are kept together at the end of the pool. Gate_up input signs and duplicate down signs take 0 bytes."""
        self._sign_plan()
        rec = self.file.tensors[name]
        weights = "streams" if rec["kind"] == "packed" else "u8"
        sign = rec["sign_in"] if self._sign_stored.get(name, False) else None
        parts = [(name, weights), (name, "s_row"), (sign, "bits"), (name, "out_signs")]
        sizes = [self.file.tensors[n]["parts"][p][1] if n and p != "s_row" and p in self.file.tensors[n]["parts"] else 0 for n, p in parts]
        if "mask" in rec["parts"]:
            sizes[3] *= 2  # the kernel expects the outputs that are off behind the signs
        return [(n, p, size) for (n, p), size in zip(parts, sizes)]

    def _shard_sizes(self, name: str) -> dict[str, int]:
        sizes = dict(self._shards[name].part_sizes())
        if not self._sign_stored.get(name, False):
            sizes["sign_in"] = 0
        return sizes

    def _own(self, name: str) -> int:
        """The inner size of the expert that `name` belongs to."""
        return self.file.tensors[name.removesuffix("gate_up").removesuffix("down") + "down"]["shape"][1]

    def _validate_tp_plan(self):
        """Check every expert against the kernel's 128-output epilogue blocks."""
        for e in range(len(self.local_widths)):
            gate_name, down_name = self.names[2 * e:2 * e + 2]
            gate, down = self._shards[gate_name], self._shards[down_name]
            width = down.k
            i0, i1 = down.cols
            expected = ((i0, i1),) if self.parts == 1 else (
                (i0, i1), (down.full_k + i0, down.full_k + i1))
            if gate.rows != expected or gate.n != self.parts * width:
                raise RuntimeError(f"{gate_name}: gate/up and down TP bounds differ")
            if self.parts == 1 and width % 128:
                raise NotImplementedError(
                    f"{gate_name}: every ungated local output must be 128-aligned, got {width}")
            if self.parts == 2 and (width % 64 or gate.n % 128):
                raise NotImplementedError(
                    f"{gate_name}: local output {gate.n} is incompatible with 128-output kernel blocks")
            up_rot = gate.rec.get("up_rot_out") or gate.rec["rot_out"]
            if self.parts == 2 and gate.rec["rot_out"] != up_rot and width % 128:
                raise NotImplementedError(
                    f"{gate_name}: mixed gate/up rotations need a 128-aligned boundary, got {width}")
            if self.file.block and width % self.file.block:
                raise NotImplementedError(
                    f"{down_name}: local input {width} is not aligned to activation block {self.file.block}")

    def _create_tp_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition):
        if num_experts * 2 != len(self.names):
            raise NotImplementedError("FITQ MoE does not support expert parallelism or a different local expert count")
        full_limit = getattr(self.moe, "intermediate_size", intermediate_size_per_partition * self.tp_size)
        for e in range(num_experts):
            gate_name, down_name = self.names[2 * e:2 * e + 2]
            gate, down = self.file.tensors[gate_name], self.file.tensors[down_name]
            own = self._own(down_name)
            want_gate, want_down = [self.parts * own, hidden_size], [hidden_size, own]
            if gate["shape"] != want_gate or down["shape"] != want_down or own > full_limit or self.parts * own % 128:
                raise ValueError(
                    f"{gate_name}/{down_name}: shapes {gate['shape']}/{down['shape']}, expected {want_gate}/{want_down}, "
                    f"inner size at most {full_limit}")
            for name in (gate_name, down_name):
                if not fits_kernels(self.file, name):
                    raise NotImplementedError(f"{name}: experts need an input rotation and a multiple of {self.file.block} inputs")
            up_rot = gate.get("up_rot_out") or gate["rot_out"]
            # Ungated outputs and mixed gate/up rotations need whole, single-rotation 128-output blocks.
            boundary = 128 if self.parts == 1 or gate["rot_out"] != up_rot else 64
            align = math.lcm(boundary, gate["rot_out"], up_rot, down["rot_in"], self.file.block or 1)
            i0, i1 = balanced_bounds(own, self.tp_rank, self.tp_size, align, down_name)
            gate_rows = [(i0, i1)] if self.parts == 1 else [(i0, i1), (own + i0, own + i1)]
            rotations = (gate["rot_out"],) if self.parts == 1 else (gate["rot_out"], up_rot)
            self._shards[gate_name] = MatrixShard(self.file, gate_name, gate_rows, (0, hidden_size), rotations)
            self._shards[down_name] = MatrixShard(self.file, down_name, [(0, hidden_size)], (i0, i1))
        self._sign_plan()
        size = 0
        for name in self.names:
            sizes = self._shard_sizes(name)
            size += sum(align_up(sizes[p], self.ALIGN) for p in ("weight_q", "sign_in", "out_signs"))
            size += sizes["s_row"]
        first = self.file.tensors[self.names[0]]
        if len({(self.file.tensors[n]["sign_in"], self.file.tensors[n]["rot_in"]) for n in self.names[::2]}) != 1:
            raise NotImplementedError(f"{self.base}: experts must share one gate_up input rotation")
        self.rot_in = first["rot_in"]
        self.local_widths = [self._shards[n].k for n in self.names[1::2]]
        self._validate_tp_plan()
        self.intermediate = max(self.local_widths)
        words = (hidden_size + 31) // 32 if self.rot_in > 1 else 0
        if hidden_size % 128 or self.intermediate % 64 or (self.file.block and self.intermediate % 128):
            raise NotImplementedError(f"{self.base}: local expert shape {hidden_size} x {self.intermediate} not supported")
        shapes = {"fitq_pool": ((size + self.ALIGN,), torch.uint8), "fitq_table": ((num_experts, 2, 6), torch.int64),
                  "fitq_sign_in": ((words,), torch.int32)}
        for attr, (shape, dtype) in shapes.items():
            layer.register_parameter(attr, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kwargs):
        if params_dtype != torch.bfloat16 or layer.apply_router_weight_on_input:
            raise ValueError("FITQ experts need bf16 activations and router weights applied after the experts")
        if self.tp_size > 1:
            return self._create_tp_weights(layer, num_experts, hidden_size, intermediate_size_per_partition)
        self._sign_plan()
        size = 0
        for name in self.names:
            # An expert may be smaller than the layer says, when its unused inner values were removed.
            own = self._own(name)
            want = [self.parts * own, hidden_size] if name.endswith("gate_up") else [hidden_size, own]
            if self.file.tensors[name]["shape"] != want or own > intermediate_size_per_partition or self.parts * own % 128:
                raise ValueError(f"{name}: shape {self.file.tensors[name]['shape']}, vLLM expects {want}, inner size at most {intermediate_size_per_partition}")
            size += sum(-(-b // self.ALIGN) * self.ALIGN for _, _, b in self._layout(name))
            size += SCALES[self.file.version].itemsize * self.file.tensors[name]["shape"][0]
            if not fits_kernels(self.file, name):
                raise NotImplementedError(f"{name}: experts need an input rotation and a multiple of {self.file.block} inputs")
        first = self.file.tensors[self.names[0]]
        if len({(self.file.tensors[n]["sign_in"], self.file.tensors[n]["rot_in"]) for n in self.names[::2]}) != 1:
            raise NotImplementedError(f"{self.base}: experts must share one gate_up input rotation")
        self.rot_in = first["rot_in"]
        self.intermediate = max(self._own(name) for name in self.names[1::2])  # the largest expert decides the size of the kernel's buffers
        words = (hidden_size + 31) // 32 if self.rot_in > 1 else 0
        if hidden_size % 128 or self.intermediate % 64:
            raise NotImplementedError(f"{self.base}: expert shape {hidden_size} x {self.intermediate} not supported")
        shapes = {"fitq_pool": ((size + self.ALIGN,), torch.uint8), "fitq_table": ((num_experts, 2, 6), torch.int64),
                  "fitq_sign_in": ((words,), torch.int32)}
        for attr, (shape, dtype) in shapes.items():
            layer.register_parameter(attr, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def _load_tp(self, layer):
        f, pool = self.file, layer.fitq_pool.data
        start = -pool.data_ptr() % self.ALIGN
        self._sign_plan()
        body = sum(sum(align_up(self._shard_sizes(n)[p], self.ALIGN)
                       for p in ("weight_q", "sign_in", "out_signs")) for n in self.names)
        at, scales, scale_at, table = 0, start + body, 0, bytearray()
        sign_ptrs: dict[bytes, int] = {}
        for name in self.names:
            shard, rec, sizes = self._shards[name], f.tensors[name], self._shard_sizes(name)
            values = shard.load()
            pointers = {}
            key = self._sign_keys.get(name)
            for attr in ("weight_q", "sign_in", "out_signs"):
                nbytes = sizes[attr]
                pointers[attr] = 0
                if attr == "sign_in" and key is not None and key in sign_ptrs:
                    pointers[attr] = sign_ptrs[key]
                    at += align_up(nbytes, self.ALIGN)
                    continue
                if nbytes:
                    value = values[attr]
                    if value.numel() * value.element_size() != nbytes:
                        raise ValueError(f"{name}.{attr}: local read has {value.numel() * value.element_size()} bytes, expected {nbytes}")
                    pointers[attr] = pool.data_ptr() + start + at
                    pool[start + at:start + at + nbytes].copy_(value.view(torch.uint8).reshape(-1))
                    if attr == "sign_in" and key is not None:
                        sign_ptrs[key] = pointers[attr]
                at += align_up(nbytes, self.ALIGN)
            nbytes = sizes["s_row"]
            s_row = pool.data_ptr() + scales + scale_at
            pool[scales + scale_at:scales + scale_at + nbytes].copy_(values["s_row"].view(torch.uint8).reshape(-1))
            scale_at += nbytes
            own = shard.n // self.parts if name.endswith("gate_up") else shard.k
            table += struct.pack("<4Qf3i", pointers["weight_q"], s_row, pointers["out_signs"], pointers["sign_in"],
                                 float(rec["unit"]) if rec["kind"] == "packed" else 1.0, code_of(rec),
                                 rec["rot_in"] | (own // 16 << 16 if own != self.intermediate else 0),
                                 rec["rot_out"] | rec.get("up_rot_out", 0) << 16)
        if at != body:
            raise RuntimeError(f"{self.base}: internal TP pool layout mismatch: {at} != {body}")
        layer.fitq_table.data.copy_(torch.frombuffer(table, dtype=torch.int64).view(-1, 2, 6))
        if self.rot_in > 1:
            sign = f.tensors[self.names[0]]["sign_in"]
            layer.fitq_sign_in.data.copy_(f.part(sign, "bits", torch.int32, tuple(layer.fitq_sign_in.shape)))

    def load(self, layer):
        if self.tp_size > 1:
            return self._load_tp(layer)
        self._sign_plan()
        f, pool = self.file, layer.fitq_pool.data
        start = -pool.data_ptr() % self.ALIGN
        at, table, weights, pieces, masks = 0, bytearray(), [], [], []
        sign_ptrs: dict[bytes, int] = {}
        rows = [f.tensors[name]["shape"][0] for name in self.names]
        scales = start + sum(-(-b // self.ALIGN) * self.ALIGN for name in self.names for _, _, b in self._layout(name))  # after everything else
        each = SCALES[f.version].itemsize
        scale_at = [pool.data_ptr() + scales + each * n for n in accumulate(rows, initial=0)]
        for name, s_row in zip(self.names, scale_at):
            rec, row = f.tensors[name], []
            for n, part, nbytes in self._layout(name):
                if nbytes:
                    pieces.append((n, part, start + at))
                row.append(pool.data_ptr() + start + at if nbytes else 0)
                if part == "out_signs" and "mask" in rec["parts"]:
                    masks.append((name, start + at + nbytes // 2, nbytes // 2))
                if part in ("streams", "u8"):
                    halves = f.halves(name)
                    size = nbytes // len(halves)
                    weights += [(half, start + at + i * size, size) for i, half in enumerate(halves)]
                at += -(-nbytes // self.ALIGN) * self.ALIGN
            w, _, sign_in, out_signs = row
            key = self._sign_keys.get(name)
            if key is not None:
                if key in sign_ptrs:
                    sign_in = sign_ptrs[key]
                else:
                    sign_ptrs[key] = sign_in
            own = self._own(name)
            # struct ExpertMat in kernels/experts.cu
            table += struct.pack("<4Qf3i", w, s_row, out_signs, sign_in, float(rec["unit"]) if rec["kind"] == "packed" else 1.0,
                                 code_of(rec), rec["rot_in"] | (own // 16 << 16 if own != self.intermediate else 0), rec["rot_out"] | ("mask" in rec["parts"]) << 15 | rec.get("up_rot_out", 0) << 16)
        f.send(pieces, pool)
        for name, begin, nbytes in masks:
            pool[begin : begin + nbytes].copy_(f.off_bits(name).view(torch.uint8))
        for rec, begin, nbytes in weights:  # to the kernel layout, in place: same size, the widths are multiples of 64
            (n, k), w = rec["shape"], pool[begin : begin + nbytes]
            if rec["kind"] == "packed":
                raw = w.view(torch.int32).view(n // 16, k // 16, -1) if f.version == 1 else w.view(torch.int32).view(k // 16, n // 16, -1).transpose(0, 1)
            else:
                raw = w.view(n, k)
            w.copy_(quads(raw).view(torch.uint8).view(-1))
        pool[scales : scales + each * sum(rows)].copy_(torch.cat([f.s_row(name) for name in self.names]).view(torch.uint8))
        layer.fitq_table.data.copy_(torch.frombuffer(table, dtype=torch.int64).view(-1, 2, 6))
        if self.rot_in > 1:
            sign = f.tensors[self.names[0]]["sign_in"]
            layer.fitq_sign_in.data.copy_(f.part(sign, "bits", torch.int32, tuple(layer.fitq_sign_in.shape)))

    def get_fused_moe_quant_config(self, layer):
        return FusedMoEQuantConfig.make()

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return fitq_experts(x, topk_ids, topk_weights, layer.fitq_pool, layer.fitq_table, layer.fitq_sign_in, self.rot_in,
                            self.intermediate, ACTIVATIONS[self.act[0]], *self.act[1:], self.file.block > 0)
