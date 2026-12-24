"""Sparse latent attention (MLA with an indexer) on an A100. vLLM's own versions start at compute capability 9.0.

Every token has its own list of cached rows, at most a few thousand. They are gathered and multiplied with TF32: bf16 numbers fit it
exactly, and the sums are fp32, as in the kernels for newer cards. Only for a bf16 cache and models without rotary dimensions.
"""
import torch
from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseBackend, FlashAttnMLASparseImpl
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

AT_ONCE = 64  # tokens; each needs 5 MB of gathered rows for 2,176 rows of 512 values


def attend(q: torch.Tensor, rows: torch.Tensor, index: torch.Tensor, counts: torch.Tensor, scale: float) -> torch.Tensor:
    """q [tokens, heads, dim] and rows [n, dim] in bf16. Token t reads rows[index[t, :counts[t]]], as keys and as values. No rows: zeros."""
    tokens, heads, dim = q.shape
    width = index.shape[1]
    out = torch.empty_like(q)
    beyond = torch.arange(width, device=q.device)[None] >= counts[:, None]
    allowed = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for at in range(0, tokens, AT_ONCE):
            part = slice(at, min(at + AT_ONCE, tokens))
            kv = rows.index_select(0, index[part].clamp(min=0).reshape(-1)).view(-1, width, dim).float()
            score = torch.bmm(q[part].float(), kv.transpose(1, 2)).mul_(scale)
            score.masked_fill_(beyond[part, None], float("-inf"))
            weight = torch.softmax(score, -1).masked_fill_(beyond[part, None], 0.0)  # the second fill: tokens without any row
            out[part] = torch.bmm(weight, kv).to(q.dtype)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allowed
    return out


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
        torch.empty(AT_ONCE * width * (dim * 6 + heads * 8), dtype=torch.uint8, device=self.topk_indices_buffer.device)  # what attend() needs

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
