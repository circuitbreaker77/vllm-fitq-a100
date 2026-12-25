"""Mistral 5 (NemoChonk).

- The file uses the names of the original checkpoint, and vLLM's own mapping translates them. The checkpoint numbers attention and
  feed-forward parts separately, vLLM numbers them together. FITQ files do either, or keep the attention's number for both. Every vLLM
  layer has one attention, so counting those in the file gives vLLM's number in all three cases.
- vLLM never quantizes the linear attention's matrices, the file does: they get our kernels too.
- Experts have no gate: `gate_up` holds only their first matrix.
- A drafter's experts may be the original MXFP4, which an A100 cannot multiply. They become plain 8-bit FITQ matrices while loading (Mxfp4Experts).
- Sparse attention: an indexer scores all earlier tokens and keeps the best 2,048. vLLM scores with DeepGEMM, which has no A100 kernels.
  On an A100 the indexer here takes over, with the same FP8 arithmetic as on newer cards:
    - keys and queries become FP8 in software (kernels/fp8_index.cu); the key cache has vLLM's layout, 132 bytes per token
    - writing: vLLM's own A100 kernels for DeepSeek V4.1 score the cached FP8 keys and select
    - prompts: one TF32 matrix multiplication. FP8 values times powers of two fit TF32 exactly, so nothing is lost
- Drafting: vLLM's Mistral 5 cannot feed drafters that read the model's inner states. DFlash2 drafters for it read the normalized input
  of some attention layers and the final output. Both exist anyway; expose_states() returns them too.
- Start it with --config-format fitq (see __init__.py): the folders have Mistral's params.json, their drafters a config.json.
- The attention's own cache must be bf16 on an A100: --kv-cache-dtype bfloat16.
"""
import struct
from dataclasses import replace
from itertools import accumulate

import torch
import triton
import triton.language as tl
from torch import nn
import vllm.envs as envs
from vllm import _custom_ops as vllm_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
from vllm.models.mistral.mistral5.nvidia import gdp
from vllm.models.mistral.mistral5.nvidia import indexer as stock
from vllm.models.mistral.mistral5.nvidia import model as mistral
from vllm.models.mistral.mistral5.nvidia import mtp
from vllm.models.mistral.mistral5.nvidia import sparse_mqa

from .quant import KERNEL_CODES, FitqConfig, FitqMoEMethod, ops, quads
from .unpack import hadamard, signs

HEADS = 16  # the scoring kernel takes multiples of 16; the model has 4, the rest are zeros
TILE = 64  # keys the scoring kernel handles together


class FitqMistral5Config(FitqConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for Mistral 5."""

    def model_layer(self, number: int) -> int:
        """The file's layer number -> vLLM's."""
        return self.blocks[number]

    def may_unpack(self, name):  # vLLM builds these two without a quantization config
        return name.endswith((".routed_expert_down_proj.weight", ".routed_expert_up_proj.weight")) or super().may_unpack(name)

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            first = self.stored.get(prefix.removeprefix("language_model.").removesuffix(".routed_experts") + ".0.w1.weight_scale")
            if first:
                return Mxfp4Experts(self.file, first.removesuffix(".0.w1.weight_scale"), layer.moe_config)
        return super().get_quant_method(layer, prefix)

    def _install_table(self):
        start = self.file.names["layers"]
        mixers = {int(n[len(start):].split(".")[0]) for n in self.file.tensors if n.startswith(start) and n.endswith(".attention_norm.weight")}
        self.blocks = blocks = [i - 1 for i in accumulate(n in mixers for n in range(self._decoder_layers()))]

        def to_vllm(name):
            if name.startswith("mtp_"):  # the built-in drafter: vLLM numbers its layer after the model's
                return mtp.map_mistral5_mtp_weight_name(name, blocks[-1] + 1, latent_moe_shortcut=True)
            return mistral.map_mistral5_weight_name(name, blocks)

        self.stored = {to_vllm(n): n for n in self.file.tensors if n.startswith((start, "mtp_"))}
        # vLLM's version translates with its own numbering and turns some matrices into FP8.
        mistral.prepare_mistral5_weights = mtp.prepare_mistral5_weights = lambda root, packed, weights, map_name: (
            (new, tensor) for name, tensor in weights if (new := to_vllm(name)) is not None)
        use_stored_linear_attention()
        expose_states()
        if is_ampere():
            sparse_mqa.Mistral5Indexer = AmpereMistral5Indexer

    def _base(self, prefix):
        """(record path with trailing dot, last part). Only experts need the path itself."""
        name = prefix.removeprefix("language_model.")
        if not name.startswith("model.layers."):
            return None
        head, _, leaf = name.rpartition(".")
        experts = self.stored.get(head.removesuffix(".routed_experts") + ".0.gate_up")
        return (experts.removesuffix("0.gate_up") if experts else head + "."), leaf

    def _records(self, prefix):
        head, _, leaf = prefix.removeprefix("language_model.").rpartition(".")
        names = [f"{head}.{part}.weight" for part in self.packed_modules_mapping.get(leaf, [leaf])]
        return [self.stored.get(n, n) for n in names]


class Mxfp4Experts(FitqMoEMethod):
    """Experts stored in MXFP4: 4-bit floats, with a power of two for every 32 inputs. Their exact values are rotated in blocks of 128 inputs and rounded
    to 8 bits with one scale per row, about 1% error. That is twice the size of MXFP4."""

    ROT, CODE = 128, KERNEL_CODES.index("plain8")

    def __init__(self, file, base, moe):
        super().__init__(file, base, moe)
        if self.parts != 1:
            raise NotImplementedError(f"{base}: MXFP4 experts with a gate")
        self.names = [f"{base}.{e}.{m}.{part}" for e in range(moe.num_experts) for m in ("w1", "w2") for part in ("weight", "weight_scale")]

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kwargs):
        if params_dtype != torch.bfloat16 or layer.apply_router_weight_on_input:
            raise ValueError("FITQ experts need bf16 activations and router weights applied after the experts")
        self.hidden, self.intermediate, self.rot_in = hidden_size, intermediate_size_per_partition, self.ROT
        if hidden_size % 128 or self.intermediate % 128:
            raise NotImplementedError(f"{self.base}: expert shape {hidden_size} x {self.intermediate} not supported")
        for name in self.names[::2]:
            n, k = self._shape(name)
            if self.file.tensors[name]["shape"] != [n, k // 2] or self.file.tensors[name + "_scale"]["shape"] != [n, k // 32]:
                raise ValueError(f"{name}: shape {self.file.tensors[name]['shape']}, expected MXFP4 of {n} x {k}")
        shapes = {"fitq_pool": ((num_experts, 2, hidden_size * self.intermediate), torch.uint8), "fitq_rows": ((num_experts, hidden_size + self.intermediate), torch.float32),
                  "fitq_table": ((num_experts, 2, 6), torch.int64), "fitq_sign_in": ((hidden_size // 32,), torch.int32), "fitq_sign_down": ((self.intermediate // 32,), torch.int32)}
        for attr, (shape, dtype) in shapes.items():
            layer.register_parameter(attr, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def _shape(self, name):
        return (self.intermediate, self.hidden) if ".w1." in name else (self.hidden, self.intermediate)

    def rounded(self, name, flips, device):
        """(bytes, row scales) of one matrix in the rotated basis."""
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0

        w = dequantize_mxfp4_e8m0(self.file.plain(name, device), self.file.plain(name + "_scale", device), torch.float32)
        w = hadamard(w * flips, self.ROT)
        scale = w.abs().amax(1).clamp(min=1e-30) / 127
        return (w / scale[:, None]).round().clamp(-127, 127).add(128).to(torch.uint8), scale

    def load(self, layer):
        pool, rows, device = layer.fitq_pool.data, layer.fitq_rows.data, layer.fitq_pool.device
        random = torch.Generator().manual_seed(0)  # any fixed signs do
        for p in (layer.fitq_sign_in, layer.fitq_sign_down):
            p.data.copy_(torch.randint(-(2**31), 2**31, p.shape, dtype=torch.int32, generator=random))
        inputs = (layer.fitq_sign_in.data, layer.fitq_sign_down.data)
        flips = (signs(inputs[0], self.hidden), signs(inputs[1], self.intermediate))
        table = bytearray()
        for i, name in enumerate(self.names[::2]):
            e, down = divmod(i, 2)
            q, scale = self.rounded(name, flips[down], device)
            to, s_row = pool[e, down], rows[e, self.intermediate:] if down else rows[e, : self.intermediate]
            to.copy_(quads(q).view(-1))
            s_row.copy_(scale)
            # struct ExpertMat in kernels/experts.cu
            table += struct.pack("<4Qf3i", to.data_ptr(), s_row.data_ptr(), 0, inputs[down].data_ptr(), 1.0, self.CODE, self.ROT, 1)
        layer.fitq_table.data.copy_(torch.frombuffer(table, dtype=torch.int64).view(-1, 2, 6))


def use_stored_linear_attention():
    """vLLM builds the linear attention's matrices without a quantization config. Give the two large ones ours: half the bytes to read."""

    def with_config(stock_class):
        class Layer(stock_class):
            def __init__(self, *args, prefix="", quant_config=None, **kwargs):
                config = get_current_vllm_config().quant_config
                if isinstance(config, FitqMistral5Config) and prefix.endswith((".wqkv_gate", ".o_proj")):
                    quant_config = config
                super().__init__(*args, prefix=prefix, quant_config=quant_config, **kwargs)

        Layer.__name__, Layer._fitq = stock_class.__name__, True
        return Layer

    for name in ("MergedColumnParallelLinear", "RowParallelLinear"):
        if not hasattr(getattr(gdp, name), "_fitq"):
            setattr(gdp, name, with_config(getattr(gdp, name)))


def expose_states():
    """Give vLLM's Mistral 5 the interface for drafters with extra inputs. State i < 40 is the normalized input of layer i's attention,
    state 40 the model's output."""
    from vllm.model_executor.models.interfaces import SupportsEagle3

    if getattr(mistral.Mistral5Model, "_fitq_states", None) is not None:
        return
    mistral.Mistral5Model._fitq_states = ()
    original = mistral.Mistral5Model.forward

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if not self._fitq_states:
            return original(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        if self.residual_in_fp32:
            hidden = hidden.float()
        streams, block_input, states = hidden.repeat(1, self.num_residual_streams), None, []
        for i, layer in enumerate(self.layers):
            if i in self._fitq_states:
                states.append(block_input[0][0])
            streams, block_input = layer(positions, streams, block_input)
        out = block_input[0][0]
        return out, states + ([out] if len(self.layers) in self._fitq_states else [])

    def set_layers(self, layers):
        if self.model.start_layer != 0 or self.model.end_layer != len(self.model.layer_specs) or self.model.sp_residual is not None:
            raise NotImplementedError("Mistral 5 with a drafter: one card only")
        if list(layers) != sorted(set(layers)) or layers[0] < 1:
            raise ValueError(f"drafter inputs {layers}: expected increasing layer numbers from 1")
        self.model._fitq_states = tuple(layers)

    mistral.Mistral5Model.forward = forward
    causal = mistral.Mistral5ForCausalLM
    for name in dir(SupportsEagle3):  # the interface is recognized by its attributes
        if not name.startswith("_") and not hasattr(causal, name):
            setattr(causal, name, getattr(SupportsEagle3, name))
    causal.supports_eagle3, causal.set_aux_hidden_state_layers = True, set_layers


class FitqMistral5MTP(mtp.Mistral5MTP):
    """The built-in drafter. vLLM lends it the model's word table and output head. Split over cards, the table is on the first card and the
    drafter on the last: there it loads a table of its own. The head it builds only to have it replaced takes no memory here."""

    def __init__(self, *, vllm_config, prefix=""):
        head = mtp.ParallelLMHead

        def placeholder(*args, **kwargs):
            with torch.device("meta"):
                return head(*args, **kwargs)

        mtp.ParallelLMHead = placeholder
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            mtp.ParallelLMHead = head
        self.has_own_embed_tokens = isinstance(self.quant_config, FitqMistral5Config) and not get_pp_group().is_first_rank

    def is_checkpoint_tensor_used(self, name):
        return super().is_checkpoint_tensor_used(name) or self.has_own_embed_tokens and name == self.quant_config.file.names["embedding"]


def drafter_layers(dflash: dict, pattern: str) -> list[int]:
    """The states a DFlash2 drafter reads, in the numbering of expose_states()."""
    ids, mode = dflash["target_layer_ids"], dflash.get("tap_mode")
    if mode == "block_readout":  # the state after layer i, as the next layer reads it
        return [i + 1 for i in ids]
    if mode == "readout":  # numbered by the checkpoint's 72 parts; one past the last is the model's output
        blocks = blocks_of_sublayers(pattern)
        if any(i < len(pattern) and pattern[i] not in "M*" for i in ids):
            raise ValueError(f"drafter inputs {ids} are not attention layers of {pattern}")
        return [blocks[i] if i < len(pattern) else blocks[-1] + 1 for i in ids]
    raise NotImplementedError(f"Mistral 5 drafter with tap_mode {mode!r}")


def _backend():
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import AmpereIndexerMetadataBuilder
    from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerBackend
    from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping

    class Builder(AmpereIndexerMetadataBuilder):
        """vLLM's A100 metadata (no DeepGEMM schedule) for a cache addressed through the block table, as vLLM's Mistral 5 addresses it."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.indexer_uses_fp4 = False
            self.slots = torch.zeros(self.vllm_config.scheduler_config.max_num_batched_tokens, dtype=torch.int64, device=self.device)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            m = common_attn_metadata
            slots = get_compressed_slot_mapping(m.num_actual_tokens, m.slot_mapping, m.query_start_loc, m.seq_lens, m.block_table_tensor,
                                                self.kv_cache_spec.block_size, compress_ratio=1, out=self.slots)
            return super().build(common_prefix_len, replace(m, slot_mapping=slots), fast_build)

    class Backend(KimiK3IndexerBackend):
        @staticmethod
        def get_builder_cls():
            return Builder

    return Backend


class AmpereIndexerCache(stock.MistralIndexerCache):
    def get_attn_backend(self):
        return _backend()


class AmpereMistral5Indexer(stock.Mistral5Indexer):
    def __init__(self, *, vllm_config, config, topk_indices_buffer, prefix):
        parallel = vllm_config.parallel_config
        if parallel.decode_context_parallel_size > 1 or parallel.prefill_context_parallel_size > 1:
            raise NotImplementedError("Mistral 5 on an A100: no context parallelism")
        if vllm_config.cache_config.cache_dtype not in ("bfloat16", "float16"):
            raise ValueError("Mistral 5 on an A100 needs --kv-cache-dtype bfloat16: the card has no FP8")
        if vllm_config.kernel_config.enable_jit_warmup:
            raise ValueError("Mistral 5 on an A100 needs --kernel-config '{\"enable_jit_warmup\": false}': vLLM would compile FP8 kernels in advance")
        cache_class, stock.MistralIndexerCache = stock.MistralIndexerCache, AmpereIndexerCache
        try:
            super().__init__(vllm_config=vllm_config, config=config, topk_indices_buffer=topk_indices_buffer, prefix=prefix)
        finally:
            stock.MistralIndexerCache = cache_class
        if not (self.is_fp8 and self.head_dim == 128 and self.n_heads <= HEADS):
            raise NotImplementedError("the A100 indexer needs FP8 keys (dsa.fp8_indexer), 128 values per head and at most 16 heads")
        self.max_len = vllm_config.model_config.max_model_len

    def forward(self, hidden_states):
        q, _ = self.wq_b(self.q_input_norm(hidden_states))
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)
        return torch.ops.fitq.mistral5_index(
            q.view(-1, self.n_heads, self.head_dim), k, weights, self.k_norm.weight, self.k_norm.bias, self.k_cache.kv_cache,
            self.topk_indices_buffer, self.k_cache.prefix, self.weights_scale, self.k_norm.eps, self.q_amax_floor, self.k_amax_floor, self.max_len)


@torch.library.custom_op("fitq::mistral5_index", mutates_args=("cache", "topk"))
def mistral5_index(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, gain: torch.Tensor, bias: torch.Tensor, cache: torch.Tensor,
                   topk: torch.Tensor, name: str, weights_scale: float, eps: float, q_floor: float, k_floor: float, max_len: int) -> None:
    """Store the step's keys, then list for every token the positions (at most topk.shape[1], -1 padded) that its attention will read."""
    _index(q, k, weights, gain, bias, cache, topk, name, weights_scale, eps, q_floor, k_floor, max_len)


@mistral5_index.register_fake
def _(q, k, weights, gain, bias, cache, topk, name, weights_scale, eps, q_floor, k_floor, max_len):
    return None


@eager_break_during_capture
def _index(q, k, weights, gain, bias, cache, topk, name, weights_scale, eps, q_floor, k_floor, max_len):
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):  # vLLM measures memory with dummy steps: claim what a real one needs
        steps = 1
        if (config := get_current_vllm_config_or_none()) is not None:
            steps = config.scheduler_config.max_num_seqs * (1 + config.num_speculative_tokens)
        torch.empty(max(logits_budget() + max_len * 128 * 5, steps * max_len * 5), dtype=torch.uint8, device=q.device)
        return
    m = metadata[name]
    values, weights = ops().fp8_queries(q.contiguous(), weights, HEADS, weights_scale, q_floor)
    ops().fp8_keys(k, gain, bias, eps, m.slot_mapping, cache, k_floor)
    decode = m.num_decode_tokens
    topk[decode : q.shape[0]] = -1
    if m.num_prefills > 0:
        prompt_topk(m.prefill.chunks, cache, values, weights, topk, q.shape[1])
    if m.num_decodes > 0:
        writing_topk(m.decode, cache, values[:decode], weights[:decode], topk[:decode], max_len)


def logits_budget() -> int:
    return envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024


def writing_topk(decode, cache, values, weights, out, max_len):
    """One row per token, read straight from the key cache. The launches are as wide as `max_len`, so that CUDA graphs can record them;
    the kernels read only each row's own length."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mqa_logits import candidate_mqa_logits
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk

    rows, lens = values.shape[0], decode.seq_lens.reshape(-1)
    # This kernel reads FP8 keys only from a list of blocks. All blocks in order: column c is key c.
    every = torch.arange(-(-max_len // TILE), dtype=torch.int32, device=out.device).expand(rows, -1).contiguous()
    scores, _ = candidate_mqa_logits(values, None, cache, weights, lens, decode.block_table, 1, every, TILE)
    decode_topk(scores, lens, out)


def e4m3_values(device) -> torch.Tensor:
    """The value of each of the 256 FP8 codes."""
    code = torch.arange(256, device=device)
    exp, frac = (code >> 3) & 15, (code & 7).float()
    value = torch.where(exp == 0, frac * 2.0**-9, (1 + frac / 8) * torch.exp2(exp.float() - 7))
    return torch.where(code >= 128, -value, value)


@triton.jit
def _scores(q, w, k, ks, out, tokens, keys, heads, stride, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, 128)
    kt = tl.load(k + n[None, :].to(tl.int64) * 128 + d[:, None], mask=(n < keys)[None, :], other=0.0)  # [128, BN]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in range(heads):  # in the order of heads, as the sum was before
        qh = tl.load(q + (m[:, None].to(tl.int64) * heads + h) * 128 + d[None, :], mask=(m < tokens)[:, None], other=0.0)
        dot = tl.dot(qh, kt, out_dtype=tl.float32)
        acc += tl.maximum(dot, 0.0) * tl.load(w + m * heads + h, mask=m < tokens, other=0.0)[:, None]
    acc *= tl.load(ks + n, mask=n < keys, other=0.0)[None, :]
    tl.store(out + m[:, None].to(tl.int64) * stride + n[None, :], acc, mask=(m < tokens)[:, None] & (n < keys)[None, :])


def prompt_scores(values, weights, k, k_scale) -> torch.Tensor:
    """score[token, key] = scale[key] * sum over heads of weight * relu(query . key). `values` [tokens, heads, 128] and `k` [keys, 128]: FP8 numbers
    (3 fraction bits), exact in fp16; the products are exact and the sums fp32, the heads added one after the other."""
    tokens, heads, dim = values.shape
    keys = k.shape[0]
    out = torch.empty(tokens, keys, device=k.device)
    _scores[(triton.cdiv(tokens, 64), triton.cdiv(keys, 128))](values.half().contiguous(), weights.float().contiguous(), k.half().contiguous(), k_scale.float().reshape(-1).contiguous(), out,
                                                                tokens, keys, heads, out.stride(0), BM=64, BN=128)
    return out


def prompt_topk(chunks, cache, values, weights, topk, heads):
    table = e4m3_values(cache.device)
    wanted = topk.shape[1]
    kept = None
    for chunk in chunks:
        n = chunk.local_total_seq_lens
        if n == 0 or chunk.token_end == chunk.token_start:
            continue
        if not chunk.skip_kv_gather or kept is None:
            raw = torch.empty((chunk.max_local_total_seq_lens, 128), dtype=torch.uint8, device=cache.device)
            scale = torch.empty((chunk.max_local_total_seq_lens, 4), dtype=torch.uint8, device=cache.device)  # one fp32 each
            vllm_ops.cp_gather_indexer_k_quant_cache(cache, raw, scale, chunk.block_table, chunk.local_cu_seq_lens)
            kept = table[raw[:n].int()], scale[:n].view(torch.float32)
        k, k_scale = kept
        step = max(1, logits_budget() // 2 // (4 * n + 1280 * heads))  # the scores, and the queries as int32, fp32 and fp16. Half the budget: larger steps are not faster
        for at in range(chunk.token_start, chunk.token_end, step):
            rows = slice(at, min(at + step, chunk.token_end))
            local = slice(rows.start - chunk.token_start, rows.stop - chunk.token_start)
            scores = prompt_scores(table[values[rows, :heads].int()], weights[rows, :heads], k, k_scale)
            # A token may see the keys start..end of this gathered block; the result counts from its request's first token.
            vllm_ops.top_k_per_row_prefill(scores, chunk.cu_seqlen_ks[local], chunk.cu_seqlen_ke[local], topk[rows], scores.shape[0],
                                           scores.stride(0), scores.stride(1), wanted)
