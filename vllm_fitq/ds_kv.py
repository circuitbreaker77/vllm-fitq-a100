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

The 584-byte V4 record layout and the ``sparse_mla(..., v4_records=True)``
interface follow vLLM's DeepSeek-V4.1 attention path (Apache-2.0; upstream PR
#66497).  The compressed-record writer is an independent implementation; the
plain BF16 fallback follows the formula of vLLM's reference ``sparse_mla``.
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


def _plain_cache_rows(cache: torch.Tensor) -> tuple[int, int]:
    if cache.dtype != torch.bfloat16:
        raise ValueError(f"plain BF16 sparse MLA needs a bfloat16 cache, got {cache.dtype}")
    if cache.dim() < 2 or cache.shape[-1] != 512:
        raise ValueError(f"plain BF16 sparse MLA needs a [..., 512] cache, got {tuple(cache.shape)}")
    if cache.dim() == 3:
        return cache.shape[1], cache.shape[0] * cache.shape[1]
    return 1, cache.shape[0]


def _gather_plain_rows(cache: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Gather cache rows by paged slot id without copying the whole cache.

    vLLM's packed caches can have a block stride larger than the row count
    times 512; gathering through the 3-D view preserves that stride instead of
    materializing a dense copy of the full cache.
    """
    rows_per_block, total_rows = _plain_cache_rows(cache)
    flat = ids.reshape(-1).to(torch.int64).clamp(min=0, max=total_rows - 1)
    if cache.dim() == 3:
        gathered = cache[flat // rows_per_block, flat % rows_per_block]
    else:
        gathered = cache[flat]
    return gathered.reshape(*ids.shape, cache.shape[-1])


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
    _plain_cache_rows(swa_cache)
    swa_w = swa_indices.shape[1]
    has_compressed = compressed_cache is not None and compressed_indices is not None
    cmp_w = compressed_indices.shape[1] if has_compressed else 0
    if has_compressed:
        if compressed_lens is None:
            raise ValueError("compressed_lens is required with compressed_indices")
        _plain_cache_rows(compressed_cache)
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
        keys = _gather_plain_rows(swa_cache, swa_ids)
        mask = swa_mask
        if has_compressed:
            cmp_ids = compressed_indices[start:end].to(torch.int64)
            cmp_len = compressed_lens[start:end].to(torch.int64)
            cmp_mask = (torch.arange(cmp_w, device=device)[None, :] < cmp_len[:, None]) & (cmp_ids >= 0)
            keys = torch.cat((keys, _gather_plain_rows(compressed_cache, cmp_ids)), dim=1)
            mask = torch.cat((mask, cmp_mask), dim=1)
        k_f = keys.to(f32)
        # Zero masked rows before the weighted sum: a stale/recycled cache page
        # can contain NaN/Inf, and 0 * NaN would poison an otherwise ignored slot.
        k_f = k_f.masked_fill(~mask.unsqueeze(-1), 0.0)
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


def _copy_plain_bf16_pipeline_rows(
    cache: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    *,
    scatter: bool,
) -> None:
    """Copy plain BF16 paged rows for the PP relay as raw [448 NoPE | 64 RoPE] rows."""
    if cache.dtype != torch.bfloat16:
        raise ValueError(f"plain BF16 pipeline copy needs a bfloat16 cache, got {cache.dtype}")
    if cache.ndim != 3 or cache.shape[-1] != 512 or cache.stride(-1) != 1:
        raise ValueError(
            f"plain BF16 pipeline copy needs a [blocks, block_size, 512] last-dim-contiguous cache, "
            f"got shape {tuple(cache.shape)} stride {tuple(cache.stride())}"
        )
    if cache.stride(1) != 512:
        raise ValueError(
            "plain BF16 pipeline copy needs 512-element rows; "
            f"got row stride {cache.stride(1)}"
        )
    if cache.stride(0) < cache.shape[1] * 512:
        raise ValueError(
            "plain BF16 pipeline copy needs a block stride at least block_size * 512; "
            f"got {cache.stride(0)} for shape {tuple(cache.shape)}"
        )
    if rows.dtype != torch.uint8 or rows.ndim != 2 or rows.shape[-1] != 1024 or not rows.is_contiguous():
        raise ValueError("plain BF16 pipeline copy needs contiguous uint8 rows of 1024 bytes")
    if positions.numel() != rows.shape[0]:
        raise ValueError(
            f"plain BF16 pipeline copy positions {positions.numel()} != rows {rows.shape[0]}"
        )
    if not slot_mapping.is_contiguous() or slot_mapping.numel() > rows.shape[0]:
        raise ValueError("plain BF16 pipeline copy needs contiguous slot_mapping no longer than rows")
    if compress_ratio not in (1, 2):
        raise ValueError(f"plain BF16 pipeline copy compress_ratio must be 1 or 2, got {compress_ratio}")
    if rows.shape[0] == 0:
        return
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        _copy_pipeline_cache_rows,
    )

    cache_bytes = cache.view(torch.uint8)
    _copy_pipeline_cache_rows[(rows.shape[0],)](
        cache_bytes,
        rows,
        positions,
        slot_mapping,
        slot_mapping.numel(),
        CACHE_STRIDE=cache_bytes.stride(0),
        CACHE_BLOCK=cache_bytes.shape[1],
        ROW_BYTES=1024,
        VALUE_BYTES=1024,
        COMPRESS_RATIO=compress_ratio,
        SCATTER=scatter,
        BLOCK=1024,
        num_warps=4,
        launch_pdl=False,
    )


def _ampere_device_active() -> bool:
    """Whether this process is running on an Ampere (SM80) CUDA device.

    Prefer upstream's platform predicate when available, but fall back to
    torch's CUDA device capability so a moved/renamed upstream module on an
    A100 cannot make the shim look inapplicable and silently leave stock
    MXFP8/NVFP4 KV records active.
    """
    try:
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere

        if is_ampere():
            return True
    except Exception:
        pass
    try:
        return bool(
            torch.cuda.is_available()
            and tuple(torch.cuda.get_device_capability()) == (8, 0)
        )
    except Exception:
        return False


def _ds_kv_interface_problems(
    *,
    base_attention: object,
    ampere_attn: object,
    ampere_indexer: object,
    pipeline_cache_ops: object,
    stock_indexer: object,
    compressor_cls: object,
    get_forward_context: object,
    rope_table_f32: object,
) -> list[str]:
    """Return a list of missing or changed upstream interfaces for the shim."""
    problems: list[str] = []

    def need(label: str, obj: object, attr: str, *, callable_: bool = False) -> None:
        if not hasattr(obj, attr):
            problems.append(f"{label}.{attr} missing")
            return
        if callable_ and not callable(getattr(obj, attr)):
            problems.append(f"{label}.{attr} is not callable")

    def need_class(label: str, module: object, attr: str) -> None:
        if not hasattr(module, attr):
            problems.append(f"{label}.{attr} missing")
            return
        if not isinstance(getattr(module, attr), type):
            problems.append(f"{label}.{attr} is not a class")

    need("vllm.models.deepseek_v41.attention", base_attention, "_use_v41_mxfp8_kv_record", callable_=True)
    need("vllm.models.deepseek_v41.attention", base_attention, "_resolve_dsv4_kv_cache_dtype", callable_=True)
    need_class("ampere.attention", ampere_attn, "AmpereSparseMLABackend")
    if hasattr(ampere_attn, "AmpereSparseMLABackend") and isinstance(
        getattr(ampere_attn, "AmpereSparseMLABackend"), type
    ):
        backend = getattr(ampere_attn, "AmpereSparseMLABackend")
        need("AmpereSparseMLABackend", backend, "supported_kv_cache_dtypes")
        dtypes = getattr(backend, "supported_kv_cache_dtypes", None)
        if dtypes is not None and not isinstance(dtypes, (list, tuple)):
            problems.append("AmpereSparseMLABackend.supported_kv_cache_dtypes is not a list/tuple")
    need_class("ampere.attention", ampere_attn, "DeepseekV41AmpereAttention")
    if hasattr(ampere_attn, "DeepseekV41AmpereAttention") and isinstance(
        getattr(ampere_attn, "DeepseekV41AmpereAttention"), type
    ):
        need(
            "DeepseekV41AmpereAttention",
            getattr(ampere_attn, "DeepseekV41AmpereAttention"),
            "packed_kv_cache_dtype",
        )
    need("ampere.attention", ampere_attn, "sparse_mla", callable_=True)
    need_class("ampere.attention", ampere_attn, "AmpereCompressor")
    if hasattr(ampere_attn, "AmpereCompressor") and isinstance(
        getattr(ampere_attn, "AmpereCompressor"), type
    ):
        need("AmpereCompressor", getattr(ampere_attn, "AmpereCompressor"), "insert_cache", callable_=True)
    need_class("ampere.indexer", ampere_indexer, "AmpereSparseAttnIndexer")
    if hasattr(ampere_indexer, "AmpereSparseAttnIndexer") and isinstance(
        getattr(ampere_indexer, "AmpereSparseAttnIndexer"), type
    ):
        need(
            "AmpereSparseAttnIndexer",
            getattr(ampere_indexer, "AmpereSparseAttnIndexer"),
            "__init__",
            callable_=True,
        )
    need("pipeline_cache_ops", pipeline_cache_ops, "copy_pipeline_cache_rows", callable_=True)
    need("pipeline_cache_ops", pipeline_cache_ops, "_copy_pipeline_cache_rows")
    need("sparse_attn_indexer", stock_indexer, "has_deep_gemm", callable_=True)
    need("DeepseekCompressor", compressor_cls, "insert_cache", callable_=True)
    if not callable(get_forward_context):
        problems.append("vllm.forward_context.get_forward_context is not callable")
    if not callable(rope_table_f32):
        problems.append("ampere.rope_table_f32 is not callable")
    return problems


def _ds_kv_shim_state_problems(
    *,
    base_attention: object,
    ampere_attn: object,
    ampere_indexer: object,
    pipeline_cache_ops: object,
    v41_mxfp8_off: object,
    resolve_dsv4_kv_cache_dtype: object,
    uses_fp8_ds_mla_layout: object,
    sparse_mla_compat: object,
    insert_cache: object,
    ampere_indexer_init: object,
    copy_pipeline_cache_rows: object,
) -> list[str]:
    """Verify the installed patches are effective, not just assigned."""
    problems: list[str] = []
    if getattr(base_attention, "_use_v41_mxfp8_kv_record", None) is not v41_mxfp8_off:
        problems.append("_use_v41_mxfp8_kv_record was not replaced")
    else:
        try:
            if base_attention._use_v41_mxfp8_kv_record() is not False:
                problems.append("_use_v41_mxfp8_kv_record does not return False")
        except Exception as exc:
            problems.append(
                f"_use_v41_mxfp8_kv_record call failed: {type(exc).__name__}: {exc}"
            )
    if getattr(base_attention, "_resolve_dsv4_kv_cache_dtype", None) is not resolve_dsv4_kv_cache_dtype:
        problems.append("_resolve_dsv4_kv_cache_dtype was not replaced")
    try:
        packed = ampere_attn.DeepseekV41AmpereAttention.packed_kv_cache_dtype
        if not isinstance(packed, property) or packed.fget(None) != "fp8_ds_mla":
            problems.append("packed_kv_cache_dtype does not resolve to fp8_ds_mla")
    except Exception as exc:
        problems.append(f"packed_kv_cache_dtype check failed: {type(exc).__name__}: {exc}")
    try:
        dtypes = list(ampere_attn.AmpereSparseMLABackend.supported_kv_cache_dtypes)
    except Exception as exc:
        problems.append(f"supported_kv_cache_dtypes check failed: {type(exc).__name__}: {exc}")
    else:
        for required in ("auto", "fp8", "fp8_ds_mla", "bfloat16"):
            if required not in dtypes:
                problems.append(f"supported_kv_cache_dtypes missing {required}")
        if "nvfp4_ds_mla" in dtypes:
            problems.append("supported_kv_cache_dtypes still allows nvfp4_ds_mla")
    if getattr(ampere_attn.DeepseekV41AmpereAttention, "_uses_fp8_ds_mla_layout", None) is not uses_fp8_ds_mla_layout:
        problems.append("_uses_fp8_ds_mla_layout was not replaced")
    if getattr(ampere_attn, "sparse_mla", None) is not sparse_mla_compat:
        problems.append("sparse_mla was not replaced")
    if getattr(ampere_attn.AmpereCompressor, "insert_cache", None) is not insert_cache:
        problems.append("AmpereCompressor.insert_cache was not replaced")
    if getattr(ampere_indexer.AmpereSparseAttnIndexer, "__init__", None) is not ampere_indexer_init:
        problems.append("AmpereSparseAttnIndexer.__init__ was not replaced")
    if getattr(pipeline_cache_ops, "copy_pipeline_cache_rows", None) is not copy_pipeline_cache_rows:
        problems.append("copy_pipeline_cache_rows was not replaced")
    if not getattr(copy_pipeline_cache_rows, "_fitq_bf16_compat", False):
        problems.append("copy_pipeline_cache_rows lacks _fitq_bf16_compat")
    return problems


def install_ds_kv_shim(*, force: bool = False) -> bool:
    """Install the SM80 DeepSeek-V4.1 FP8/BF16 KV shim (idempotent).

    Returns True after installing the shim, False when the current platform is
    not Ampere (unless ``force`` is set for tests).

    On Ampere an import failure, a changed upstream interface, or a failed /
    partial patch raises ``RuntimeError`` instead of returning False: FITQ
    DeepSeek must not silently continue on upstream's MXFP8/NVFP4 KV defaults.
    """
    ampere_active = _ampere_device_active()
    try:
        from vllm.models.deepseek_v41 import attention as base_attention
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
            attention as ampere_attn,
            rope_table_f32,
        )
        from vllm.models.deepseek_v41.compressor import DeepseekCompressor
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers import sparse_attn_indexer as stock_indexer
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as ampere_indexer
        from vllm.models.deepseek_v41.common.ops import fused_compress_quant_cache as pipeline_cache_ops
    except Exception as exc:
        if ampere_active:
            raise RuntimeError(
                "DeepSeek-V4.1 FP8 KV shim cannot install on Ampere: required "
                f"upstream vLLM module import failed ({type(exc).__name__}: {exc}); "
                "refusing to leave FITQ DeepSeek on stock MXFP8/NVFP4 KV records"
            ) from exc
        return False
    if getattr(ampere_attn, _SHIM_MARK, False):
        return True
    if not force and not ampere_active:
        return False

    problems = _ds_kv_interface_problems(
        base_attention=base_attention,
        ampere_attn=ampere_attn,
        ampere_indexer=ampere_indexer,
        pipeline_cache_ops=pipeline_cache_ops,
        stock_indexer=stock_indexer,
        compressor_cls=DeepseekCompressor,
        get_forward_context=get_forward_context,
        rope_table_f32=rope_table_f32,
    )
    if problems:
        raise RuntimeError(
            "DeepSeek-V4.1 FP8 KV shim cannot install on Ampere: upstream vLLM "
            "interface changed (" + "; ".join(problems) + "); refusing to leave "
            "FITQ DeepSeek on stock MXFP8/NVFP4 KV records"
        )

    _missing = object()
    prev_marker = getattr(ampere_attn, _SHIM_MARK, _missing)
    prev_use = base_attention._use_v41_mxfp8_kv_record
    prev_resolve = base_attention._resolve_dsv4_kv_cache_dtype
    prev_dtypes = ampere_attn.AmpereSparseMLABackend.supported_kv_cache_dtypes
    prev_packed = ampere_attn.DeepseekV41AmpereAttention.__dict__.get(
        "packed_kv_cache_dtype", _missing
    )
    prev_uses_layout = ampere_attn.DeepseekV41AmpereAttention.__dict__.get(
        "_uses_fp8_ds_mla_layout", _missing
    )
    prev_sparse = ampere_attn.sparse_mla
    prev_comp_insert = ampere_attn.AmpereCompressor.__dict__.get("insert_cache", _missing)
    prev_indexer_init = ampere_indexer.AmpereSparseAttnIndexer.__dict__.get(
        "__init__", _missing
    )
    prev_copy_rows = pipeline_cache_ops.copy_pipeline_cache_rows

    def _restore() -> list[str]:
        errors: list[str] = []

        def restore_attr(obj: object, attr: str, previous: object) -> None:
            try:
                if previous is _missing:
                    if hasattr(obj, attr):
                        delattr(obj, attr)
                else:
                    setattr(obj, attr, previous)
            except Exception as exc:
                errors.append(f"{attr}: {type(exc).__name__}: {exc}")

        restore_attr(ampere_attn, _SHIM_MARK, prev_marker)
        restore_attr(base_attention, "_use_v41_mxfp8_kv_record", prev_use)
        restore_attr(base_attention, "_resolve_dsv4_kv_cache_dtype", prev_resolve)
        restore_attr(ampere_attn.AmpereSparseMLABackend, "supported_kv_cache_dtypes", prev_dtypes)
        restore_attr(
            ampere_attn.DeepseekV41AmpereAttention, "packed_kv_cache_dtype", prev_packed
        )
        restore_attr(
            ampere_attn.DeepseekV41AmpereAttention, "_uses_fp8_ds_mla_layout", prev_uses_layout
        )
        restore_attr(ampere_attn, "sparse_mla", prev_sparse)
        restore_attr(ampere_attn.AmpereCompressor, "insert_cache", prev_comp_insert)
        restore_attr(ampere_indexer.AmpereSparseAttnIndexer, "__init__", prev_indexer_init)
        restore_attr(pipeline_cache_ops, "copy_pipeline_cache_rows", prev_copy_rows)
        return errors

    def v41_mxfp8_off() -> bool:
        return False

    v41_mxfp8_off._fitq_v41_mxfp8_off = True

    try:
        # 584-byte V4 records for both caches: no V4.1 MXFP8/NVFP4 layout, no
        # NVFP4 compressed records, no 512-byte page alignment.
        base_attention._use_v41_mxfp8_kv_record = v41_mxfp8_off
        original_resolve = prev_resolve

        def resolve_dsv4_kv_cache_dtype(use_fp8_ds_mla_layout, kv_cache_dtype, cache_config,
                                        packed_kv_cache_dtype="fp8_ds_mla"):
            dsv4_kv_layout(kv_cache_dtype)  # reject NVFP4/unknown cache dtypes here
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

        original_sparse_mla = prev_sparse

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

        original_indexer_init = prev_indexer_init

        def ampere_indexer_init(self, *args, **kwargs):
            # The stock SparseAttnIndexer built here is unused (forward_cuda calls the SM80 op);
            # its constructor refuses to run without DeepGEMM, so bypass the check just for this init.
            has_deep_gemm, stock_indexer.has_deep_gemm = stock_indexer.has_deep_gemm, lambda: True
            try:
                original_indexer_init(self, *args, **kwargs)
            finally:
                stock_indexer.has_deep_gemm = has_deep_gemm

        ampere_indexer.AmpereSparseAttnIndexer.__init__ = ampere_indexer_init

        original_copy_rows = prev_copy_rows
        if not getattr(original_copy_rows, "_fitq_bf16_compat", False):
            def copy_pipeline_cache_rows(cache, rows, positions, slot_mapping, compress_ratio, *, scatter):
                if cache.dtype == torch.bfloat16:
                    return _copy_plain_bf16_pipeline_rows(
                        cache, rows, positions, slot_mapping, compress_ratio, scatter=scatter
                    )
                return original_copy_rows(
                    cache, rows, positions, slot_mapping, compress_ratio, scatter=scatter
                )

            copy_pipeline_cache_rows._fitq_bf16_compat = True
            pipeline_cache_ops.copy_pipeline_cache_rows = copy_pipeline_cache_rows
        else:
            copy_pipeline_cache_rows = original_copy_rows

        problems = _ds_kv_shim_state_problems(
            base_attention=base_attention,
            ampere_attn=ampere_attn,
            ampere_indexer=ampere_indexer,
            pipeline_cache_ops=pipeline_cache_ops,
            v41_mxfp8_off=v41_mxfp8_off,
            resolve_dsv4_kv_cache_dtype=resolve_dsv4_kv_cache_dtype,
            uses_fp8_ds_mla_layout=_uses_fp8_ds_mla_layout,
            sparse_mla_compat=sparse_mla_compat,
            insert_cache=insert_cache,
            ampere_indexer_init=ampere_indexer_init,
            copy_pipeline_cache_rows=copy_pipeline_cache_rows,
        )
        if problems:
            raise RuntimeError(
                "DeepSeek-V4.1 FP8 KV shim partially installed on Ampere "
                f"({'; '.join(problems)}); refusing to leave FITQ DeepSeek on "
                "stock MXFP8/NVFP4 KV records"
            )
        setattr(ampere_attn, _SHIM_MARK, True)
        return True
    except Exception as exc:
        rollback_errors = _restore()
        message = str(exc)
        if not (
            isinstance(exc, RuntimeError)
            and message.startswith("DeepSeek-V4.1 FP8 KV shim")
        ):
            message = (
                "DeepSeek-V4.1 FP8 KV shim failed to install on Ampere "
                f"({type(exc).__name__}: {exc}); refusing to leave FITQ DeepSeek "
                "on stock MXFP8/NVFP4 KV records"
            )
        if rollback_errors:
            message += "; rollback incomplete: " + "; ".join(rollback_errors)
        raise RuntimeError(message) from exc


__all__ = ["install_ds_kv_shim", "sparse_mla_plain_bf16"]
