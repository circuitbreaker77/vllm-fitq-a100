# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""SM80 DeepSeek-V4.1 MLA KV compatibility shim.

On unmodified upstream vLLM, the SM80 DeepSeek-V4.1 attention selects the
V4.1 MXFP8/NVFP4 cache layout on Ampere: the sliding-window cache uses
528-byte MXFP8 records and the compressed cache uses 288-byte NVFP4 records.

This shim steers Ampere to the 584-byte V4 FP8 MLA KV record layout that
upstream Hopper uses, through the existing ``sparse_mla(..., v4_records=True)``
CuTe kernel.  With ``--kv-cache-dtype auto`` or ``fp8`` (or ``fp8_ds_mla``)
both SWA and compressed caches use 584-byte FP8 records; no NVFP4/FP4 KV is
allocated or written.  ``--kv-cache-dtype bfloat16`` selects plain BF16 rows
and uses a correctness-first PyTorch sparse-MLA fallback (the upstream Ampere
attention kernel only reads packed records).

The shim changes only the DeepSeek-V4.1 Ampere attention/compressor/bay layout
selection; it does not touch the generic attention or model code.
"""
from __future__ import annotations

import torch

_SHIM_MARK = "_fitq_ds_kv_shim"


def _is_plain_bf16_cache_dtype(cache_dtype: object) -> bool:
    return str(cache_dtype) == "bfloat16"


def dsv4_kv_layout(cache_dtype: object) -> str:
    """Classify ``--kv-cache-dtype`` for the SM80 DeepSeek-V4.1 shim.

    Returns ``"plain_bf16"`` or ``"fp8_v4"``.  The V4.1 NVFP4 compressed KV
    layout is rejected explicitly.
    """
    value = str(cache_dtype or "auto").lower()
    if value == "bfloat16":
        return "plain_bf16"
    if value in ("auto", "fp8", "fp8_ds_mla"):
        return "fp8_v4"
    if value in ("nvfp4_ds_mla", "nvfp4"):
        raise ValueError(
            "DeepSeek-V4.1 FP4 KV cache (nvfp4_ds_mla) is not supported; "
            "use FP8 (auto/fp8/fp8_ds_mla) or BF16 KV"
        )
    raise ValueError(f"unsupported DeepSeek-V4.1 KV cache dtype {cache_dtype!r}")


def _plain_cache_rows(cache: torch.Tensor) -> torch.Tensor:
    if cache.dtype != torch.bfloat16:
        raise ValueError(f"plain BF16 sparse MLA needs a bfloat16 cache, got {cache.dtype}")
    if cache.dim() < 2 or cache.shape[-1] != 512:
        raise ValueError(f"plain BF16 sparse MLA needs a [..., 512] cache, got {tuple(cache.shape)}")
    if not cache.is_contiguous():
        cache = cache.contiguous()
    return cache.view(-1, 512)


def sparse_mla_plain_bf16(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    compressed_indices: torch.Tensor | None,
    compressed_lens: torch.Tensor | None,
    sink: torch.Tensor,
    scale: float,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    out: torch.Tensor,
    splits: int | None = None,
    v4_records: bool = False,
) -> None:
    """Correctness-first sparse MLA over plain BF16 KV rows.

    ``q``/``out`` are ``[tokens, heads, 512]``; ``swa_indices`` and
    ``compressed_indices`` hold paged slot ids (``block * block_size + pos``
    into the flattened cache) with lengths in ``*_lens``.  The attention sink
    adds one logit per head to the softmax denominator.  When ``positions``
    and ``cos_sin_cache`` are given the output's RoPE dims 448..511 are
    inverse-rotated to match the packed kernel's contract.
    """
    del splits, v4_records
    if q.dim() != 3 or q.shape[-1] != 512:
        raise ValueError(f"q must be [tokens, heads, 512], got {tuple(q.shape)}")
    tokens, heads, dim = q.shape
    if tokens == 0:
        return
    if out.shape[:2] != (tokens, heads) or out.shape[-1] != dim:
        raise ValueError(f"out shape {tuple(out.shape)} does not match q {tuple(q.shape)}")
    swa_flat = _plain_cache_rows(swa_cache)
    swa_w = swa_indices.shape[1]
    has_compressed = compressed_cache is not None and compressed_indices is not None
    cmp_w = compressed_indices.shape[1] if has_compressed else 0
    if has_compressed:
        if compressed_lens is None:
            raise ValueError("compressed_lens is required with compressed_indices")
        cmp_flat = _plain_cache_rows(compressed_cache)
    max_keys = swa_w + cmp_w
    if max_keys == 0:
        out.zero_()
        return
    device = q.device
    # Keep the gather workspace bounded: a few million bf16 values per chunk.
    per_row = max_keys * dim
    chunk = max(1, min(32, 4_000_000 // max(1, per_row)))
    for start in range(0, tokens, chunk):
        end = min(tokens, start + chunk)
        count = end - start
        swa_ids = swa_indices[start:end].to(torch.int64)
        swa_len = swa_lens[start:end].to(torch.int64)
        swa_mask = (torch.arange(swa_w, device=device)[None, :] < swa_len[:, None]) & (swa_ids >= 0)
        f32 = torch.float32
        keys = swa_flat[swa_ids.clamp(min=0, max=swa_flat.shape[0] - 1)]
        mask = swa_mask
        if has_compressed:
            cmp_ids = compressed_indices[start:end].to(torch.int64)
            cmp_len = compressed_lens[start:end].to(torch.int64)
            cmp_mask = (torch.arange(cmp_w, device=device)[None, :] < cmp_len[:, None]) & (cmp_ids >= 0)
            keys = torch.cat(
                (keys, cmp_flat[cmp_ids.clamp(min=0, max=cmp_flat.shape[0] - 1)]), dim=1
            )
            mask = torch.cat((mask, cmp_mask), dim=1)
        k_f = keys.to(f32)
        q_f = q[start:end].to(f32)
        scores = torch.matmul(q_f, k_f.transpose(1, 2)) * float(scale)
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        sink_col = sink[:heads].to(f32).view(1, heads, 1).expand(count, heads, 1)
        probs = torch.softmax(torch.cat((scores, sink_col), dim=2), dim=2)
        result = torch.matmul(probs[:, :, :max_keys], k_f).to(torch.bfloat16)
        if positions is not None and cos_sin_cache is not None:
            pos = positions[start:end].to(torch.int64)
            cs = cos_sin_cache[pos]
            cos = cs[:, :32].to(f32)[:, None, :]
            sin = cs[:, 32:64].to(f32)[:, None, :]
            even = result[:, :, 448:512:2].to(f32)
            odd = result[:, :, 449:512:2].to(f32)
            rotated = torch.stack((even * cos + odd * sin, odd * cos - even * sin), dim=-1)
            result[:, :, 448:512] = rotated.reshape(count, heads, 64).to(torch.bfloat16)
        out[start:end].copy_(result.to(out.dtype))


def install_ds_kv_shim(*, force: bool = False) -> bool:
    """Install the SM80 DeepSeek-V4.1 FP8/BF16 KV shim (idempotent).

    Returns True after installing the shim, False when the current platform is
    not Ampere (unless ``force`` is set for tests).
    """
    try:
        from vllm.models.deepseek_v41 import attention as base_attention
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
            attention as ampere_attn,
            is_ampere,
            rope_table_f32,
        )
        from vllm.models.deepseek_v41.compressor import DeepseekCompressor
        from vllm.forward_context import get_forward_context
    except Exception:
        return False
    if getattr(ampere_attn, _SHIM_MARK, False):
        return True
    if not force and not is_ampere():
        return False

    # 584-byte V4 records for both caches: no V4.1 MXFP8/NVFP4 layout, no
    # NVFP4 compressed records, no 512-byte page alignment.
    base_attention._use_v41_mxfp8_kv_record = lambda: False
    original_resolve = base_attention._resolve_dsv4_kv_cache_dtype

    def resolve_dsv4_kv_cache_dtype(use_fp8_ds_mla_layout, kv_cache_dtype, cache_config,
                                    packed_kv_cache_dtype="fp8_ds_mla"):
        if str(kv_cache_dtype) in ("nvfp4_ds_mla", "nvfp4"):
            raise ValueError(
                "DeepSeek-V4.1 FP4 KV cache (nvfp4_ds_mla) is not supported; "
                "use FP8 (auto/fp8/fp8_ds_mla) or BF16 KV"
            )
        if str(packed_kv_cache_dtype) == "nvfp4_ds_mla":
            packed_kv_cache_dtype = "fp8_ds_mla"
        return original_resolve(
            use_fp8_ds_mla_layout, kv_cache_dtype, cache_config, packed_kv_cache_dtype
        )

    base_attention._resolve_dsv4_kv_cache_dtype = resolve_dsv4_kv_cache_dtype
    ampere_attn.AmpereSparseMLABackend.supported_kv_cache_dtypes = [
        "auto",
        "fp8",
        "fp8_ds_mla",
        "bfloat16",
    ]
    ampere_attn.DeepseekV41AmpereAttention.packed_kv_cache_dtype = property(
        lambda self: "fp8_ds_mla"
    )

    def _uses_fp8_ds_mla_layout(self) -> bool:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vc = get_current_vllm_config_or_none()
        except Exception:
            vc = None
        dtype = getattr(getattr(vc, "cache_config", None), "cache_dtype", None)
        return not _is_plain_bf16_cache_dtype(dtype)

    ampere_attn.DeepseekV41AmpereAttention._uses_fp8_ds_mla_layout = _uses_fp8_ds_mla_layout

    original_sparse_mla = ampere_attn.sparse_mla

    def sparse_mla_compat(q, swa_cache, swa_indices, swa_lens, compressed_cache,
                          compressed_indices, compressed_lens, sink, scale, positions,
                          cos_sin_cache, out, splits=None, v4_records=False):
        if swa_cache.dtype == torch.bfloat16:
            return sparse_mla_plain_bf16(
                q, swa_cache, swa_indices, swa_lens, compressed_cache,
                compressed_indices, compressed_lens, sink, scale, positions,
                cos_sin_cache, out, splits=splits, v4_records=v4_records,
            )
        return original_sparse_mla(
            q, swa_cache, swa_indices, swa_lens, compressed_cache,
            compressed_indices, compressed_lens, sink, scale, positions,
            cos_sin_cache, out, splits=splits, v4_records=True,
        )

    ampere_attn.sparse_mla = sparse_mla_compat

    def insert_cache(self, latent, positions, rotary_emb) -> None:
        if latent is None:
            return
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        slot_mapping = attn_metadata[self.k_cache_prefix].slot_mapping
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        if kv_cache.dtype == torch.bfloat16:
            return DeepseekCompressor.insert_cache(self, latent, positions, rotary_emb)
        if kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] == 584:
            from .quant import ops

            latent = latent.contiguous()
            positions = positions.contiguous()
            slot_mapping = slot_mapping.contiguous()
            ops().v41_store_compressed_records(
                latent, positions, slot_mapping, rope_table_f32(rotary_emb),
                kv_cache, int(self.compress_ratio),
            )
            return
        raise NotImplementedError(
            "SM80 DeepSeek-V4.1 supports FP8 V4 (584-byte) or plain BF16 KV caches, "
            f"not shape {tuple(kv_cache.shape)} dtype {kv_cache.dtype}"
        )

    ampere_attn.AmpereCompressor.insert_cache = insert_cache
    setattr(ampere_attn, _SHIM_MARK, True)
    return True


__all__ = ["install_ds_kv_shim", "sparse_mla_plain_bf16"]
