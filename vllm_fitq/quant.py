"""FITQ quantization config and linear / output-head methods for vLLM."""
import math
import pathlib
import re
import struct
from functools import cache
from itertools import accumulate

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from .fitqfile import CODES, SCALES, FitqFile

MATRIX = ("packed", "plain8")
MAX_ROWS = 4096  # rows per kernel call
SMALL = 2 << 20  # weights of a layer up to which bf16 is faster than FITQ: three launches take longer than reading the extra bytes
small: set[str] = set()  # the matrices of such layers. Not in the config: vLLM gives a drafter a copy of it


@cache
def ops():
    torch.ops.load_library(str(pathlib.Path(__file__).with_name("_fitqk.so")))
    return torch.ops._fitqk


ACTIVATIONS = {"silu": 0, "silu_clamp": 1, "silu_softcap": 2, "gelu_tanh": 3, "relu2_tanh": 4}  # numbering of kernels/experts.cu
KERNEL_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8", "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
                "fq3", "fq4p5", "fq5p5", "fq6")  # numbering of kernels/codec.cuh
SAME_CODES = {"fq3p5": "t3p5", "fq4": "t4", "fq5": "t5"}  # FITQ 2.0 kept these three


def code_of(rec) -> int:
    return KERNEL_CODES.index(SAME_CODES.get(rec["code"], rec["code"]) if rec["kind"] == "packed" else "plain8")


def fits_kernels(file: FitqFile, name: str) -> bool:
    """FITQ 2.0: activations are scaled per 128 inputs, and matrices without an input rotation are not meant for int8 activations at all."""
    rec = file.tensors[name]
    return not file.block or (rec["rot_in"] > 1 and rec["shape"][1] % file.block == 0)


def quads(w: torch.Tensor) -> torch.Tensor:
    """File layout -> kernel layout: four neighbouring tiles interleaved word by word, inputs padded to a multiple of 64."""
    if w.dtype == torch.uint8:
        n, k = w.shape
        pad = -k % 64  # stored bytes are weight + 128; padded inputs are always 0, so any byte works
        w = nn.functional.pad(w, (0, pad)).view(n, -1, 4, 4, 4).transpose(2, 3).reshape(n // 16, 16, -1, 64)
        return w.transpose(1, 2).reshape(n, -1)  # 16 outputs' bytes for the same 64 inputs together: read as one run
    n, tiles, words = w.shape
    return nn.functional.pad(w, (0, 0, 0, -tiles % 4)).view(n, -1, 4, words).transpose(2, 3).contiguous()


# One opaque op per group of matrices that share an input. torch.compile sees only its output shape, so the row
# count can stay symbolic; the kernel choice below runs on real sizes, and CUDA graphs replay without this Python.
@torch.library.custom_op("fitq::linear", mutates_args=())
def fitq_linear(x: torch.Tensor, weights: list[torch.Tensor], s_rows: list[torch.Tensor],
                out_signs: list[torch.Tensor], sign_in: torch.Tensor, codes: list[int], units: list[float],
                rot_outs: list[int], rot_in: int, order: list[int], width: int, blocks: bool = False) -> torch.Tensor:
    if x.shape[0] > MAX_ROWS:
        return torch.cat([fitq_linear(c.contiguous(), weights, s_rows, out_signs, sign_in, codes, units, rot_outs,
                                      rot_in, order, width, blocks) for c in x.split(MAX_ROWS)])
    if x.shape[0] == 0:
        return x.new_empty((0, width))
    x = x.contiguous()
    coded = [i for i, c in enumerate(codes) if c >= 0]
    pick = lambda values: [values[i] for i in coded]
    y = ops().linear(x, pick(weights), pick(s_rows), pick(out_signs), sign_in, pick(codes), pick(units), pick(rot_outs), rot_in, 0, blocks)
    if order == list(range(len(coded))):
        return y
    outs = dict(zip(coded, y.split([s_rows[i].numel() for i in coded], -1)))
    # code -1: stored unquantized (bf16)
    return torch.cat([outs[i] if i in outs else torch.mm(x, weights[i].t()) for i in order], dim=-1)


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
    return ops().experts(x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), table, sign_in, rot_in,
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

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            base = self._base(f"{prefix}.x")[0].rstrip(".").removesuffix(".routed_experts")
            if self.file.tensors.get(f"{base}.down_proj", {}).get("kind") == "exact":
                return None  # all experts of the layer unquantized in one block (a drafter's): vLLM's own method
            if f"{base}.0.gate_up" not in self.file.tensors:
                raise ValueError(f"{prefix}: no experts named {base}.0.gate_up in the file")
            return FitqMoEMethod(self.file, base, layer.moe_config)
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


class FitqMatrix(nn.Module):
    """One stored matrix, in the file's rotated basis."""

    def __init__(self, file: FitqFile, name: str):
        super().__init__()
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

    def load(self, file: FitqFile):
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
        if getattr(layer, "tp_size", 1) != 1:
            raise NotImplementedError("vllm-fitq supports one GPU per model for now")
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ needs --dtype bfloat16, not {params_dtype}")
        shapes = [tuple(self.file.tensors[n]["shape"]) for n in self.names]
        # vLLM may split one stored matrix further (q, k, v inside in_proj_qkv): every stored edge must be one of its edges.
        stored, wanted = list(accumulate(s[0] for s in shapes)), list(accumulate(output_partition_sizes))
        if stored[-1] != wanted[-1] or not set(stored) <= set(wanted) or any(s[1] != input_size for s in shapes):
            raise ValueError(f"{self.names}: file shapes {shapes}, vLLM expects {output_partition_sizes} x {input_size}")
        unique = list(dict.fromkeys(self.names))
        layer.fitq = nn.ModuleList([FitqMatrix(self.file, n) for n in unique])
        self.order = [unique.index(n) for n in self.names]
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
        out = fitq_linear(x.reshape(-1, x.shape[-1]), [m.weight_q for m in ms], [m.s_row for m in ms],
                          [m.out_signs for m in ms], ms[self.lead].sign_in, *self.args)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


class FitqMoEMethod(FusedMoEMethodBase):
    """Routed experts, each with its own code type, run by one fused kernel."""

    ALIGN = 512

    def __init__(self, file: FitqFile, base: str, moe):
        super().__init__(moe)
        if moe.moe_parallel_config.tp_size != 1 or moe.moe_parallel_config.ep_size != 1:
            raise NotImplementedError("vllm-fitq supports one GPU per model for now")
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

    def _layout(self, name: str) -> list[tuple[str, str, int]]:
        """(record, part, bytes) of the four buffers the kernel wants: weights, row scales, input signs, output signs. Row scales: 0 bytes here,
        they are kept together at the end of the pool."""
        rec = self.file.tensors[name]
        weights = "streams" if rec["kind"] == "packed" else "u8"
        parts = [(name, weights), (name, "s_row"), (rec["sign_in"], "bits"), (name, "out_signs")]
        sizes = [self.file.tensors[n]["parts"][p][1] if n and p != "s_row" and p in self.file.tensors[n]["parts"] else 0 for n, p in parts]
        if "mask" in rec["parts"]:
            sizes[3] *= 2  # the kernel expects the outputs that are off behind the signs
        return [(n, p, size) for (n, p), size in zip(parts, sizes)]

    def _own(self, name: str) -> int:
        """The inner size of the expert that `name` belongs to."""
        return self.file.tensors[name.removesuffix("gate_up").removesuffix("down") + "down"]["shape"][1]

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kwargs):
        if params_dtype != torch.bfloat16 or layer.apply_router_weight_on_input:
            raise ValueError("FITQ experts need bf16 activations and router weights applied after the experts")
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

    def load(self, layer):
        f, pool = self.file, layer.fitq_pool.data
        start = -pool.data_ptr() % self.ALIGN
        at, table, weights, pieces, masks = 0, bytearray(), [], [], []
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
