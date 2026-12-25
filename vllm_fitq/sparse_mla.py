"""Sparse latent attention (MLA with an indexer) on an A100. vLLM's own versions start at compute capability 9.0.

Every token has its own list of cached rows, at most a few thousand. They are gathered and multiplied as bf16 with fp32 sums, as in the
kernels for newer cards. Only for a bf16 cache. Hy4 Flash (hy4flash.py) uses attend_rows() too, with sinks and rotary dimensions.
"""
import torch
import triton
import triton.language as tl
from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseBackend, FlashAttnMLASparseImpl
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

FUSED = 64  # tokens from which kernels/sparse_attention.cu is faster than the products below: it takes one block per token
AT_ONCE = 64  # tokens; each needs 2.2 MB of gathered rows for 2,176 rows of 512 values, and 2.2 MB of scores


@triton.jit
def _weights(score, index, count, sink, out, scale, width, heads, BLOCK: tl.constexpr, BY_INDEX: tl.constexpr, SINK: tl.constexpr):
    """One row of scores -> softmax weights as the sum of two bf16 numbers (high bits, remainder: 16 bits, more than TF32's 11).
    Valid places: those before the token's count, or (BY_INDEX) those with a row number >= 0. SINK: one more key of that logit, with no value.
    A token with nothing valid and no sink gets zeros."""
    row = tl.program_id(0)
    token = row // heads
    offs = tl.arange(0, BLOCK)
    inside = offs < width
    if BY_INDEX:
        ok = inside & (tl.load(index + token.to(tl.int64) * width + offs, mask=inside, other=-1) >= 0)
    else:
        ok = inside & (offs < tl.load(count + token))
    x = tl.load(score + row.to(tl.int64) * width + offs, mask=inside, other=0.0) * scale
    x = tl.where(ok, x, float("-inf"))
    top = tl.max(x, 0)
    if SINK:
        s = tl.load(sink + row % heads)
        top = tl.maximum(top, s)
    e = tl.where(ok, tl.exp(x - top), 0.0)
    total = tl.sum(e, 0)
    if SINK:
        total += tl.exp(s - top)
    w = tl.where(total > 0, e / total, 0.0)
    hi = w.to(tl.bfloat16)
    lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
    base = out + (token.to(tl.int64) * 2 * heads + row % heads) * width
    tl.store(base + offs, hi, mask=inside)
    tl.store(base + heads * width + offs, lo, mask=inside)


def workspace(tokens, width, heads, dim, values):
    """Bytes attend_rows() holds at once for `tokens`: gathered rows (bf16) and their row numbers (int64), scores (fp32), weights (two bf16 parts), the products (fp32) and their sum."""
    return tokens * (width * (dim * 2 + 8 + heads * 4 + heads * 4) + heads * values * 14)


def attend_rows(q, rows, index, scale, counts=None, sinks=None, values=None):
    """q [tokens, heads, dim] and rows [n, dim] in bf16. Token t reads rows[index[t]] as keys; the first `values` numbers of a row are its value.
    Valid places: the first counts[t] of index[t] or, without counts, those with index >= 0. sinks [heads] fp32: the logit of one more key without a value.
    No valid place and no sink: zeros. bf16 products are exact in fp32 and the sums are fp32, as in the kernels for newer cards; the softmax weights are split in two bf16 numbers."""
    tokens, heads, dim = q.shape
    width = index.shape[1]
    values, by_index = values or dim, counts is None
    if tokens >= FUSED and heads in (32, 64) and dim in (512, 576) and values == 512 and rows.data_ptr() % 16 == 0 and rows.stride(0) % 8 == 0:
        from .quant import ops

        none = q.new_empty(0)
        return ops().sparse_attention(q.contiguous(), rows, index.int(), none.int() if by_index else counts.int().contiguous(), none.float() if sinks is None else sinks.float().contiguous(), scale, values)
    out = q.new_empty((tokens, heads, values))
    block = triton.next_power_of_2(width)
    # The kernel below reads them without strides, and callers pass slices: short prompts use only the first places of a wider list.
    index = index.contiguous()
    counts = counts.contiguous() if counts is not None else index
    sinks = sinks.contiguous() if sinks is not None else None
    for at in range(0, tokens, AT_ONCE):
        part = slice(at, min(at + AT_ONCE, tokens))
        n = part.stop - at
        kv = rows.index_select(0, index[part].clamp(min=0).reshape(-1)).view(n, width, dim)
        score = torch.bmm(q[part], kv.transpose(1, 2), out_dtype=torch.float32)
        weight = torch.empty(n, 2 * heads, width, dtype=torch.bfloat16, device=q.device)
        _weights[(n * heads,)](score, index[part], counts[part], sinks if sinks is not None else score, weight, scale, width, heads,
                               BLOCK=block, BY_INDEX=by_index, SINK=sinks is not None)
        both = torch.bmm(weight, kv[..., :values], out_dtype=torch.float32).view(n, 2, heads, values)
        out[part] = (both[:, 0] + both[:, 1]).to(q.dtype)
    return out


def attend(q: torch.Tensor, rows: torch.Tensor, index: torch.Tensor, counts: torch.Tensor, scale: float) -> torch.Tensor:
    """Token t reads rows[index[t, :counts[t]]], as keys and as values. No rows: zeros."""
    return attend_rows(q, rows, index, scale, counts=counts.int())


class AmpereMLASparseBackend(FlashAttnMLASparseBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name():
        return "FITQ_MLA_SPARSE_A100"

    @classmethod
    def supports_hisparse(cls):
        return False

    @staticmethod
    def get_impl_cls():
        return AmpereMLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability):
        return capability.major == 8

    @classmethod
    def supports_combination(cls, head_size, dtype, kv_cache_dtype, *args, **kwargs):
        if kv_cache_dtype not in (None, "auto", "bfloat16"):
            return "sparse MLA on an A100 needs --kv-cache-dtype bfloat16 (or auto)"
        return None


class AmpereMLASparseImpl(FlashAttnMLASparseImpl):
    supports_shardq = False
    # vLLM's dense path for prompts up to 2,048 tokens would reserve 6.4 GiB, and compute the same tokens another way.
    supports_dense_mha_prefill = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.qk_rope_head_dim:
            raise NotImplementedError("sparse MLA on an A100: no rotary dimensions")

    def reserve_workspace(self):
        super().reserve_workspace()
        width, heads, dim = self.topk_indices_buffer.shape[1], self.num_heads, self.kv_lora_rank
        torch.empty(workspace(AT_ONCE, width, heads, dim, dim), dtype=torch.uint8, device=self.topk_indices_buffer.device)  # what attend() needs

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        # Prompts shorter than the list: used entries come first, so the rest can go. Steps that only write may be recorded: full width.
        self.longest = None if attn_metadata.num_decode_tokens >= attn_metadata.num_actual_tokens else attn_metadata.max_seq_len
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def _forward_mqa_kernel(self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode):
        q = q[0] if isinstance(q, tuple) else q
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        return attend(q, rows, topk_indices[:, : self.longest], valid_counts, self.scale), None


def no_dense_workspace(model):
    """vLLM's trial step reserves memory for the dense path (see above) whether a layer has one or not."""
    for m in model.modules():
        if isinstance(getattr(m, "impl", None), AmpereMLASparseImpl):
            m._chunked_prefill_workspace_size = 0


def install():
    """vLLM's registry has a place for replacements. On an A100 no version of its own competes for it."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    register_backend(AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE, f"{__name__}.AmpereMLASparseBackend")
