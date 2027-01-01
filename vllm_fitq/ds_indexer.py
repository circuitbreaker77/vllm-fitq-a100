# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Default-off SM80 Triton prefill/decode indexer for DeepSeek-V4.1.

Upstream SM80 DeepSeek-V4.1 indexer logits (``ampere/mqa_logits.py``, CuTe
DSL) score one query token per CTA.  This module adds the production port of
the 2026-12-30 Triton MXFP4 microbench:

* ragged prefill: G=8 consecutive query rows per CTA share each decoded key
  tile (K reuse), with a dynamic ``tl.range(..., num_stages=2)`` key loop;
  groups that straddle a request boundary (mixed ``row_starts``) fall back to
  per-row scoring inside the same CTA;
* paged decode: G=1 (one row per CTA) with the same dynamic
  ``num_stages=2`` key loop; row grouping regresses decode on the DS shapes
  and is intentionally not used.

The shim is installed only when ``VLLM_FITQ_DS_INDEXER_KREUSE`` is truthy
(default off).  Unsupported shapes (other head counts, FP8/compact candidate
rows, decode ``group != 1``) call the original upstream function unchanged.
Prefill logits differ from the G=1 reference only by FP32 accumulation order
(observed ``max_abs <= 9.8e-4``; the top-k overlap is 1.0 at every DS shape).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

HEAD_DIM = 128
BLOCK_BYTES = 64
SCALE_BYTES = 4
KEY_BYTES = 68
TILE_N = 64
TILES_PER_CTA = 8
PREFILL_GROUP_ROWS = 8
DECODE_GROUP_ROWS = 1
STAGES = 2
PREFILL_SUPPORTED_HEADS = (16, 32)
DECODE_SUPPORTED_HEADS = (16, 32, 64)

_MARK = "_fitq_ds_indexer_kreuse"
_ENV = "VLLM_FITQ_DS_INDEXER_KREUSE"
_TRUTHY = ("1", "true", "yes", "on")


def ds_indexer_kreuse_enabled() -> bool:
    """Whether the DS indexer K-reuse shim is enabled (default off)."""
    value = os.environ.get(_ENV)
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY


def _jit_with_opts(**opts):
    """``triton.jit`` with options, tolerating the CPU test stub's one-arg jit."""
    if opts:
        try:
            return triton.jit(**opts)
        except TypeError:
            return triton.jit
    return triton.jit


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# Triton kernels (MXFP4 E2M1 x UE8M0 -> BF16 MMA, weighted ReLU head sum)
# ---------------------------------------------------------------------------


@_jit_with_opts(do_not_specialize=["rows"])
def _mxfp4_indexer_prefill_kernel(
    q_vals_ptr,
    q_scales_ptr,
    q_vs0,
    q_vs1,
    q_ss0,
    q_ss1,
    w_ptr,
    w_s0,
    k_vals_ptr,
    k_scales_ptr,
    k_vs0,
    k_ss0,
    ks_ptr,
    ke_ptr,
    out_ptr,
    out_s0,
    out_width,
    rows,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    N_COLS: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    STAGES: tl.constexpr,
    HEAD_PAD: tl.constexpr,
):
    pid_g = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    r0 = pid_g * GROUP_ROWS

    g_offs = tl.arange(0, GROUP_ROWS)
    row_local = r0 + g_offs
    row_valid = row_local < rows
    ks_g = tl.load(ks_ptr + row_local, mask=row_valid, other=0).to(tl.int64)
    ke_g = tl.load(ke_ptr + row_local, mask=row_valid, other=0).to(tl.int64)
    lens = tl.where(row_valid, tl.maximum(ke_g - ks_g, 0), 0)
    max_len = tl.max(lens, axis=0)
    cta_base = pid_k * (TILE_N * TILES_PER_CTA)
    if cta_base >= max_len:
        return

    ks0 = tl.load(ks_ptr + r0).to(tl.int64)
    mixed = tl.sum(tl.where(row_valid & (ks_g != ks0), 1, 0), axis=0)
    d = tl.arange(0, HEAD_DIM)
    scales4 = tl.arange(0, 4)
    byte_offs = tl.arange(0, 64)
    n_local = tl.arange(0, TILE_N)

    if mixed == 0:
        c_offs = tl.arange(0, N_COLS)
        cg = c_offs // NUM_HEADS
        ch = c_offs % NUM_HEADS
        q_row = r0 + cg
        q_valid = q_row < rows
        q_bytes = tl.load(
            q_vals_ptr
            + q_row[:, None].to(tl.int64) * q_vs0
            + ch[:, None].to(tl.int64) * q_vs1
            + byte_offs[None, :],
            mask=q_valid[:, None],
            other=0,
        ).to(tl.uint32)
        q_nib = tl.reshape(tl.join(q_bytes & 0xF, q_bytes >> 4), (N_COLS, HEAD_DIM))
        q_sc = tl.load(
            q_scales_ptr
            + q_row[:, None].to(tl.int64) * q_ss0
            + ch[:, None].to(tl.int64) * q_ss1
            + scales4[None, :],
            mask=q_valid[:, None],
            other=0,
        ).to(tl.uint32)
        q_sc_exp = tl.reshape(
            tl.broadcast_to(q_sc[:, :, None], (N_COLS, 4, 32)),
            (N_COLS, HEAD_DIM),
        )
        q_vbits = ((q_nib & 8) << 28) | ((q_nib & 7) << 22)
        q_scale = (q_sc_exp << 23).to(tl.float32, bitcast=True)
        q_bf = (
            q_vbits.to(tl.float32, bitcast=True) * 8.507059173023462e37 * q_scale
        ).to(tl.bfloat16)
        q_t = tl.trans(q_bf)
        w_vec = tl.load(
            w_ptr + q_row.to(tl.int64) * w_s0 + ch, mask=q_valid, other=0.0
        ).to(tl.float32)

        tile_start = pid_k * TILES_PER_CTA
        tiles_total = tl.cdiv(max_len, TILE_N)
        tile_end = tl.minimum(tile_start + TILES_PER_CTA, tiles_total)
        for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
            n_offs = tile * TILE_N + n_local
            n_mask = n_offs < max_len
            krow = ks0 + n_offs.to(tl.int64)
            k_bytes = tl.load(
                k_vals_ptr
                + krow[:, None] * k_vs0
                + byte_offs[None, :],
                mask=n_mask[:, None],
                other=0,
            ).to(tl.uint32)
            k_nib = tl.reshape(tl.join(k_bytes & 0xF, k_bytes >> 4), (TILE_N, HEAD_DIM))
            k_sc = tl.load(
                k_scales_ptr
                + krow[:, None] * k_ss0
                + scales4[None, :],
                mask=n_mask[:, None],
                other=0,
            ).to(tl.uint32)
            k_sc_exp = tl.reshape(
                tl.broadcast_to(k_sc[:, :, None], (TILE_N, 4, 32)),
                (TILE_N, HEAD_DIM),
            )
            k_vbits = ((k_nib & 8) << 28) | ((k_nib & 7) << 22)
            k_scale = (k_sc_exp << 23).to(tl.float32, bitcast=True)
            k_bf = (
                k_vbits.to(tl.float32, bitcast=True)
                * 8.507059173023462e37
                * k_scale
            ).to(tl.bfloat16)
            scores = tl.dot(k_bf, q_t, out_dtype=tl.float32)
            act = tl.maximum(scores, 0.0) * w_vec[None, :]
            act3 = tl.reshape(act, (TILE_N, GROUP_ROWS, NUM_HEADS))
            logits_g = tl.sum(act3, axis=2)
            val = tl.where(
                n_offs[:, None].to(tl.int64) < lens[None, :],
                logits_g,
                -float("inf"),
            )
            out_ptrs = (
                out_ptr
                + row_local[None, :].to(tl.int64) * out_s0
                + n_offs[:, None].to(tl.int64)
            )
            tl.store(
                out_ptrs,
                val,
                mask=row_valid[None, :] & (n_offs[:, None] < out_width),
            )
    else:
        # Group straddles a request boundary: score each row against its own
        # key range with the per-row padded-head dot.
        h_offs = tl.arange(0, HEAD_PAD)
        h_mask = h_offs < NUM_HEADS
        for g in tl.range(0, GROUP_ROWS):
            row_local_g = r0 + g
            if row_local_g < rows:
                ks_r = tl.load(ks_ptr + row_local_g).to(tl.int64)
                ke_r = tl.load(ke_ptr + row_local_g).to(tl.int64)
                len_r = tl.maximum(ke_r - ks_r, 0)
                if len_r > 0:
                    q_bytes = tl.load(
                        q_vals_ptr
                        + row_local_g.to(tl.int64) * q_vs0
                        + h_offs[:, None].to(tl.int64) * q_vs1
                        + byte_offs[None, :],
                        mask=h_mask[:, None],
                        other=0,
                    ).to(tl.uint32)
                    q_nib = tl.reshape(
                        tl.join(q_bytes & 0xF, q_bytes >> 4), (HEAD_PAD, HEAD_DIM)
                    )
                    q_sc = tl.load(
                        q_scales_ptr
                        + row_local_g.to(tl.int64) * q_ss0
                        + h_offs[:, None].to(tl.int64) * q_ss1
                        + scales4[None, :],
                        mask=h_mask[:, None],
                        other=0,
                    ).to(tl.uint32)
                    q_sc_exp = tl.reshape(
                        tl.broadcast_to(q_sc[:, :, None], (HEAD_PAD, 4, 32)),
                        (HEAD_PAD, HEAD_DIM),
                    )
                    q_vbits = ((q_nib & 8) << 28) | ((q_nib & 7) << 22)
                    q_scale = (q_sc_exp << 23).to(tl.float32, bitcast=True)
                    q_bf = (
                        q_vbits.to(tl.float32, bitcast=True)
                        * 8.507059173023462e37
                        * q_scale
                    ).to(tl.bfloat16)
                    q_row_t = tl.trans(q_bf)
                    w_row = tl.load(
                        w_ptr + row_local_g.to(tl.int64) * w_s0 + h_offs,
                        mask=h_mask,
                        other=0.0,
                    ).to(tl.float32)
                    tile_start = pid_k * TILES_PER_CTA
                    tiles_total = tl.cdiv(len_r, TILE_N)
                    tile_end = tl.minimum(tile_start + TILES_PER_CTA, tiles_total)
                    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
                        n_offs = tile * TILE_N + n_local
                        n_mask = n_offs < len_r
                        krow = ks_r + n_offs.to(tl.int64)
                        k_bytes = tl.load(
                            k_vals_ptr
                            + krow[:, None] * k_vs0
                            + byte_offs[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        ).to(tl.uint32)
                        k_nib = tl.reshape(
                            tl.join(k_bytes & 0xF, k_bytes >> 4),
                            (TILE_N, HEAD_DIM),
                        )
                        k_sc = tl.load(
                            k_scales_ptr
                            + krow[:, None] * k_ss0
                            + scales4[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        ).to(tl.uint32)
                        k_sc_exp = tl.reshape(
                            tl.broadcast_to(k_sc[:, :, None], (TILE_N, 4, 32)),
                            (TILE_N, HEAD_DIM),
                        )
                        k_vbits = ((k_nib & 8) << 28) | ((k_nib & 7) << 22)
                        k_scale = (k_sc_exp << 23).to(tl.float32, bitcast=True)
                        k_bf = (
                            k_vbits.to(tl.float32, bitcast=True)
                            * 8.507059173023462e37
                            * k_scale
                        ).to(tl.bfloat16)
                        scores = tl.dot(k_bf, q_row_t, out_dtype=tl.float32)
                        lg = tl.sum(
                            tl.maximum(scores, 0.0) * w_row[None, :], axis=1
                        )
                        val = tl.where(n_offs.to(tl.int64) < len_r, lg, -float("inf"))
                        tl.store(
                            out_ptr
                            + row_local_g.to(tl.int64) * out_s0
                            + n_offs.to(tl.int64),
                            val,
                            mask=n_offs < out_width,
                        )


@_jit_with_opts(do_not_specialize=["rows"])
def _mxfp4_indexer_paged_kernel(
    q_vals_ptr,
    q_scales_ptr,
    q_vs0,
    q_vs1,
    q_ss0,
    q_ss1,
    w_ptr,
    w_s0,
    k_cache_ptr,
    k_cache_block_stride,
    block_size,
    lens_ptr,
    block_table_ptr,
    bt_s0,
    out_ptr,
    out_s0,
    out_width,
    rows,
    next_n,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    N_COLS: tl.constexpr,
    TILE_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    if row >= rows:
        return
    length = tl.load(lens_ptr + row).to(tl.int64)
    if length <= 0:
        return
    tiles_total = tl.cdiv(length, TILE_N)
    n_splits = tl.num_programs(0).to(tl.int64)
    per_cta = tl.cdiv(tiles_total, n_splits)
    tile_begin = pid_s * per_cta
    tile_end = tl.minimum(tile_begin + per_cta, tiles_total)
    if tile_begin >= tile_end:
        return

    h_offs = tl.arange(0, N_COLS)
    h_mask = h_offs < NUM_HEADS
    d = tl.arange(0, HEAD_DIM)
    scales4 = tl.arange(0, 4)
    byte_offs = tl.arange(0, 64)
    q_bytes = tl.load(
        q_vals_ptr
        + row * q_vs0
        + h_offs[:, None].to(tl.int64) * q_vs1
        + byte_offs[None, :],
        mask=h_mask[:, None],
        other=0,
    ).to(tl.uint32)
    q_nib = tl.reshape(tl.join(q_bytes & 0xF, q_bytes >> 4), (N_COLS, HEAD_DIM))
    q_sc = tl.load(
        q_scales_ptr
        + row * q_ss0
        + h_offs[:, None].to(tl.int64) * q_ss1
        + scales4[None, :],
        mask=h_mask[:, None],
        other=0,
    ).to(tl.uint32)
    q_sc_exp = tl.reshape(
        tl.broadcast_to(q_sc[:, :, None], (N_COLS, 4, 32)),
        (N_COLS, HEAD_DIM),
    )
    q_vbits = ((q_nib & 8) << 28) | ((q_nib & 7) << 22)
    q_scale = (q_sc_exp << 23).to(tl.float32, bitcast=True)
    q_bf = (
        q_vbits.to(tl.float32, bitcast=True) * 8.507059173023462e37 * q_scale
    ).to(tl.bfloat16)
    q_t = tl.trans(q_bf)
    w_vec = tl.load(w_ptr + row * w_s0 + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    n_local = tl.arange(0, TILE_N)
    request = row // next_n
    bt_row_ptr = block_table_ptr + request * bt_s0
    for tile in tl.range(tile_begin, tile_end, num_stages=STAGES):
        n_offs = tile * TILE_N + n_local
        n_mask = n_offs < length
        blk = tl.load(
            bt_row_ptr + (n_offs // block_size), mask=n_mask, other=0
        ).to(tl.int64)
        in_blk = n_offs % block_size
        base = blk * k_cache_block_stride
        k_bytes = tl.load(
            k_cache_ptr
            + base[:, None]
            + in_blk[:, None].to(tl.int64) * 64
            + byte_offs[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint32)
        k_nib = tl.reshape(tl.join(k_bytes & 0xF, k_bytes >> 4), (TILE_N, HEAD_DIM))
        k_sc = tl.load(
            k_cache_ptr
            + base[:, None]
            + block_size * 64
            + in_blk[:, None].to(tl.int64) * 4
            + scales4[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint32)
        k_sc_exp = tl.reshape(
            tl.broadcast_to(k_sc[:, :, None], (TILE_N, 4, 32)),
            (TILE_N, HEAD_DIM),
        )
        k_vbits = ((k_nib & 8) << 28) | ((k_nib & 7) << 22)
        k_scale = (k_sc_exp << 23).to(tl.float32, bitcast=True)
        k_bf = (
            k_vbits.to(tl.float32, bitcast=True)
            * 8.507059173023462e37
            * k_scale
        ).to(tl.bfloat16)
        scores = tl.dot(k_bf, q_t, out_dtype=tl.float32)
        logits = tl.sum(tl.maximum(scores, 0.0) * w_vec[None, :], axis=1)
        val = tl.where(n_offs.to(tl.int64) < length, logits, -float("inf"))
        tl.store(
            out_ptr + row * out_s0 + n_offs.to(tl.int64),
            val,
            mask=n_offs < out_width,
        )


# ---------------------------------------------------------------------------
# Host wrappers / launch helpers
# ---------------------------------------------------------------------------


def _check_query(q_values, q_scales, weights):
    rows, heads = q_values.shape[:2]
    assert q_values.shape[2:] == (BLOCK_BYTES,) and q_values.dtype == torch.uint8
    assert q_scales is not None
    assert q_scales.shape == (rows, heads, SCALE_BYTES) and q_scales.dtype == torch.uint8
    assert q_values.is_contiguous() and q_scales.is_contiguous()
    assert weights.shape == (rows, heads) and weights.dtype == torch.float32
    assert weights.is_contiguous()
    return rows, heads


def _num_sms(device_index) -> int:
    try:
        from vllm.utils.platform_utils import num_compute_units

        return int(num_compute_units(device_index))
    except Exception:
        index = device_index if device_index is not None else torch.cuda.current_device()
        return int(torch.cuda.get_device_properties(index).multi_processor_count)


def _decode_splits_target(device_index, group: int) -> int:
    sms = _num_sms(device_index)
    return (8 if group == 1 else 4) * sms


def _run_prefill(
    q_values,
    q_scales,
    k_values,
    k_scales,
    weights,
    row_starts,
    row_ends,
    max_len,
    *,
    group_rows: int = PREFILL_GROUP_ROWS,
    stages: int = STAGES,
):
    rows, heads = q_values.shape[:2]
    out_width = max(int(max_len), 1)
    out = torch.empty((rows, out_width), dtype=torch.float32, device=q_values.device)
    if rows == 0 or max_len <= 0:
        return out
    row_starts = row_starts.contiguous()
    row_ends = row_ends.contiguous()
    head_pad = max(16, _next_power_of_2(heads))
    grid = (
        (rows + group_rows - 1) // group_rows,
        (out_width + TILE_N * TILES_PER_CTA - 1) // (TILE_N * TILES_PER_CTA),
    )
    _mxfp4_indexer_prefill_kernel[grid](
        q_values,
        q_scales,
        q_values.stride(0),
        q_values.stride(1),
        q_scales.stride(0),
        q_scales.stride(1),
        weights,
        weights.stride(0),
        k_values,
        k_scales,
        k_values.stride(0),
        k_scales.stride(0),
        row_starts,
        row_ends,
        out,
        out.stride(0),
        out_width,
        rows,
        NUM_HEADS=heads,
        HEAD_DIM=HEAD_DIM,
        GROUP_ROWS=group_rows,
        N_COLS=group_rows * heads,
        TILE_N=TILE_N,
        TILES_PER_CTA=TILES_PER_CTA,
        STAGES=stages,
        HEAD_PAD=head_pad,
        num_warps=4,
    )
    return out


def _run_paged(
    q_values,
    q_scales,
    k_cache,
    weights,
    lens,
    block_table,
    next_n,
    max_len,
    splits=None,
    *,
    stages: int = STAGES,
):
    rows, heads = q_values.shape[:2]
    width = max(int(max_len), 1)
    padded = (width + 3) // 4 * 4
    out = torch.empty((rows, padded), dtype=torch.float32, device=q_values.device)[
        :, :width
    ]
    if rows == 0 or width == 0:
        return out
    if splits is None:
        tiles = (width + TILE_N - 1) // TILE_N
        target = _decode_splits_target(q_values.device.index, 1)
        splits = min(tiles, max(1, (target + rows - 1) // rows))
    splits = max(1, int(splits))
    lens = lens.contiguous()
    grid = (splits, rows)
    _mxfp4_indexer_paged_kernel[grid](
        q_values,
        q_scales,
        q_values.stride(0),
        q_values.stride(1),
        q_scales.stride(0),
        q_scales.stride(1),
        weights,
        weights.stride(0),
        k_cache,
        k_cache.stride(0),
        k_cache.shape[1],
        lens,
        block_table,
        block_table.stride(0),
        out,
        out.stride(0),
        width,
        rows,
        next_n,
        NUM_HEADS=heads,
        HEAD_DIM=HEAD_DIM,
        N_COLS=_next_power_of_2(heads),
        TILE_N=TILE_N,
        STAGES=stages,
        num_warps=4,
    )
    return out


def _can_prefill(q_values, q_scales, k_values, k_scales, weights, row_starts, row_ends, max_len):
    if q_scales is None:
        return False
    if q_values.dim() != 3 or q_values.shape[2:] != (BLOCK_BYTES,):
        return False
    if q_values.dtype != torch.uint8 or q_scales.dtype != torch.uint8:
        return False
    rows, heads = q_values.shape[:2]
    if heads not in PREFILL_SUPPORTED_HEADS:
        return False
    if q_scales.shape != (rows, heads, SCALE_BYTES):
        return False
    if not (q_values.is_contiguous() and q_scales.is_contiguous()):
        return False
    if weights.shape != (rows, heads) or weights.dtype != torch.float32:
        return False
    if not weights.is_contiguous():
        return False
    if k_values.dim() != 2 or k_values.shape[1:] != (BLOCK_BYTES,):
        return False
    if k_values.dtype != torch.uint8 or k_scales.dtype != torch.uint8:
        return False
    if k_values.shape[0] != k_scales.shape[0] or k_scales.shape[1:] != (SCALE_BYTES,):
        return False
    if not (k_values.is_contiguous() and k_scales.is_contiguous()):
        return False
    if row_starts.dtype != torch.int32 or row_ends.dtype != torch.int32:
        return False
    if row_starts.numel() != rows or row_ends.numel() != rows:
        return False
    if int(max_len) < 0:
        return False
    return True


def _can_paged(q_values, q_scales, k_cache, weights, lens, block_table, next_n, max_len, group):
    if group != 1 or q_scales is None:
        return False
    if q_values.dim() != 3 or q_values.shape[2:] != (BLOCK_BYTES,):
        return False
    if q_values.dtype != torch.uint8 or q_scales.dtype != torch.uint8:
        return False
    rows, heads = q_values.shape[:2]
    if heads not in DECODE_SUPPORTED_HEADS:
        return False
    if q_scales.shape != (rows, heads, SCALE_BYTES):
        return False
    if not (q_values.is_contiguous() and q_scales.is_contiguous()):
        return False
    if weights.shape != (rows, heads) or weights.dtype != torch.float32:
        return False
    if not weights.is_contiguous():
        return False
    if lens.dtype != torch.int32 or lens.numel() != rows:
        return False
    if block_table.dtype != torch.int32 or block_table.dim() != 2 or block_table.stride(1) != 1:
        return False
    if k_cache.dtype != torch.uint8 or k_cache.dim() != 3:
        return False
    if k_cache.shape[1] * KEY_BYTES > k_cache.stride(0):
        return False
    if int(next_n) < 1 or int(max_len) < 0:
        return False
    return True


def mqa_logits_kreuse(
    q_values,
    q_scales,
    k_values,
    k_scales,
    weights,
    row_starts,
    row_ends,
    max_len,
    *,
    original=None,
):
    """Prefill entry point: G=8 K-reuse kernel for supported MXFP4 shapes."""
    supported = _can_prefill(
        q_values, q_scales, k_values, k_scales, weights, row_starts, row_ends, max_len
    )
    if not supported:
        if original is None:
            raise ValueError("unsupported ragged MXFP4 indexer shape/config")
        return original(
            q_values, q_scales, k_values, k_scales, weights, row_starts, row_ends, max_len
        )
    _check_query(q_values, q_scales, weights)
    assert k_values.is_contiguous() and k_scales.is_contiguous()
    assert row_starts.dtype == torch.int32 and row_ends.dtype == torch.int32
    return _run_prefill(
        q_values, q_scales, k_values, k_scales, weights, row_starts, row_ends, max_len
    )


def paged_mqa_logits_kreuse(
    q_values,
    q_scales,
    k_cache,
    weights,
    lens,
    block_table,
    next_n,
    max_len,
    splits=None,
    group=1,
    *,
    original=None,
):
    """Decode entry point: G=1 dynamic-stage kernel for supported shapes."""
    supported = _can_paged(
        q_values, q_scales, k_cache, weights, lens, block_table, next_n, max_len, group
    )
    if not supported:
        if original is None:
            raise ValueError("unsupported paged MXFP4 indexer shape/config")
        return original(
            q_values,
            q_scales,
            k_cache,
            weights,
            lens,
            block_table,
            next_n,
            max_len,
            splits=splits,
            group=group,
        )
    _check_query(q_values, q_scales, weights)
    assert lens.dtype == torch.int32 and lens.numel() == q_values.shape[0]
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert k_cache.dtype == torch.uint8 and k_cache.shape[1] * KEY_BYTES <= k_cache.stride(0)
    return _run_paged(
        q_values,
        q_scales,
        k_cache,
        weights,
        lens,
        block_table,
        next_n,
        max_len,
        splits=splits,
    )


# ---------------------------------------------------------------------------
# Shim installation (default-off env gate, rollback on failure)
# ---------------------------------------------------------------------------


def _make_wrappers(original_logits, original_paged):
    def mqa_logits(
        q_values, q_scales, k_values, k_scales, weights, row_starts, row_ends, max_len
    ):
        return mqa_logits_kreuse(
            q_values,
            q_scales,
            k_values,
            k_scales,
            weights,
            row_starts,
            row_ends,
            max_len,
            original=original_logits,
        )

    def paged_mqa_logits(
        q_values,
        q_scales,
        k_cache,
        weights,
        lens,
        block_table,
        next_n,
        max_len,
        splits=None,
        group=1,
    ):
        return paged_mqa_logits_kreuse(
            q_values,
            q_scales,
            k_cache,
            weights,
            lens,
            block_table,
            next_n,
            max_len,
            splits=splits,
            group=group,
            original=original_paged,
        )

    mqa_logits._fitq_ds_indexer_kreuse = True
    paged_mqa_logits._fitq_ds_indexer_kreuse = True
    return mqa_logits, paged_mqa_logits


def _install_on_module(module) -> bool:
    if getattr(module, _MARK, False):
        return True
    if not callable(getattr(module, "mqa_logits", None)):
        raise RuntimeError(
            "DS indexer K-reuse shim: upstream mqa_logits.mqa_logits missing or not callable"
        )
    if not callable(getattr(module, "paged_mqa_logits", None)):
        raise RuntimeError(
            "DS indexer K-reuse shim: upstream mqa_logits.paged_mqa_logits missing or not callable"
        )
    prev_logits = module.mqa_logits
    prev_paged = module.paged_mqa_logits
    had_marker = hasattr(module, _MARK)
    prev_marker = getattr(module, _MARK, None)
    wrappers = _make_wrappers(prev_logits, prev_paged)
    try:
        module.mqa_logits, module.paged_mqa_logits = wrappers
        if getattr(module, "mqa_logits", None) is not wrappers[0]:
            raise RuntimeError("DS indexer K-reuse shim: mqa_logits was not installed")
        if getattr(module, "paged_mqa_logits", None) is not wrappers[1]:
            raise RuntimeError("DS indexer K-reuse shim: paged_mqa_logits was not installed")
        setattr(module, _MARK, True)
        return True
    except Exception as exc:
        try:
            module.mqa_logits = prev_logits
            module.paged_mqa_logits = prev_paged
            if had_marker:
                setattr(module, _MARK, prev_marker)
            elif hasattr(module, _MARK):
                delattr(module, _MARK)
        except Exception:
            pass
        if isinstance(exc, RuntimeError) and str(exc).startswith("DS indexer K-reuse shim"):
            raise
        raise RuntimeError(
            f"DS indexer K-reuse shim failed: {type(exc).__name__}: {exc}"
        ) from exc


def install_ds_indexer_shim(*, force: bool = False, module=None) -> bool:
    """Install the DS indexer K-reuse wrappers when the env gate is on.

    Returns True when installed (or already installed), False when the gate is
    off.  Raises on a changed upstream interface when the gate is on.
    """
    if not force and not ds_indexer_kreuse_enabled():
        return False
    if module is None:
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
                mqa_logits as module,
            )
        except Exception as exc:
            raise RuntimeError(
                "DS indexer K-reuse shim cannot install: upstream DeepSeek-V4.1 "
                f"Ampere mqa_logits module import failed ({type(exc).__name__}: {exc})"
            ) from exc
    return _install_on_module(module)


# ---------------------------------------------------------------------------
# CPU references and parity gates (shared by CPU tests and GPU validation)
# ---------------------------------------------------------------------------


def decode_mxfp4_rows(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """CPU reference: MXFP4 value bytes + UE8M0 scales -> BF16 [rows, 128]."""
    values = values.to(torch.int64)
    scales = scales.to(torch.int64)
    lo = values & 0xF
    hi = (values >> 4) & 0xF
    nib = torch.stack((lo, hi), dim=-1).reshape(values.shape[0], HEAD_DIM)
    vbits = ((nib & 8) << 28) | ((nib & 7) << 22)
    f = vbits.to(torch.int32).view(torch.float32) * 8.507059173023462e37
    scale_f = (scales << 23).to(torch.int32).view(torch.float32)
    scale_f = scale_f.repeat_interleave(32, dim=-1)
    return (f * scale_f).to(torch.bfloat16)


def mqa_logits_reference(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_values: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    """CPU reference for ragged MXFP4 indexer logits (valid columns only)."""
    rows, heads = q_values.shape[:2]
    out_width = max(int(max_len), 1)
    out = torch.full((rows, out_width), float("-inf"), dtype=torch.float32)
    if k_values.shape[0] == 0:
        return out
    q_bf = decode_mxfp4_rows(q_values.reshape(rows * heads, BLOCK_BYTES), q_scales.reshape(rows * heads, SCALE_BYTES)).reshape(rows, heads, HEAD_DIM).float()
    k_bf = decode_mxfp4_rows(k_values, k_scales).float()
    for r in range(rows):
        ks = int(row_starts[r])
        ke = int(row_ends[r])
        n = max(0, min(ke - ks, out_width))
        if n == 0:
            continue
        k = k_bf[ks : ks + n]
        scores = torch.einsum("nd,hd->nh", k, q_bf[r])
        act = torch.clamp_min(scores, 0.0) * weights[r].float()[None, :]
        out[r, :n] = act.sum(dim=1)
    return out


def paged_mqa_logits_reference(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    lens: torch.Tensor,
    block_table: torch.Tensor,
    next_n: int,
    max_len: int,
) -> torch.Tensor:
    """CPU reference for paged MXFP4 indexer logits (valid columns only)."""
    rows, heads = q_values.shape[:2]
    width = max(int(max_len), 1)
    out = torch.full((rows, width), float("-inf"), dtype=torch.float32)
    block_size = k_cache.shape[1]
    q_bf = decode_mxfp4_rows(q_values.reshape(rows * heads, BLOCK_BYTES), q_scales.reshape(rows * heads, SCALE_BYTES)).reshape(rows, heads, HEAD_DIM).float()
    for r in range(rows):
        length = max(0, min(int(lens[r]), width))
        if length == 0:
            continue
        request = r // next_n
        keys = []
        for n in range(length):
            blk = int(block_table[request, n // block_size])
            off = n % block_size
            page = k_cache[blk]
            key_bytes = page.reshape(-1)[off * BLOCK_BYTES : (off + 1) * BLOCK_BYTES]
            scale_bytes = page.reshape(-1)[
                block_size * BLOCK_BYTES + off * SCALE_BYTES :
                block_size * BLOCK_BYTES + (off + 1) * SCALE_BYTES
            ]
            keys.append((key_bytes, scale_bytes))
        kv = torch.stack([k for k, _ in keys])
        sv = torch.stack([s for _, s in keys])
        k_bf = decode_mxfp4_rows(kv, sv).float()
        scores = torch.einsum("nd,hd->nh", k_bf, q_bf[r])
        act = torch.clamp_min(scores, 0.0) * weights[r].float()[None, :]
        out[r, :length] = act.sum(dim=1)
    return out


def topk_overlap(
    a: torch.Tensor,
    b: torch.Tensor,
    row_lens: torch.Tensor,
    k: int,
    max_rows: int = 64,
) -> dict:
    """Exact top-k overlap between two logits rows over each valid range."""
    rows = a.shape[0]
    step = max(1, rows // max_rows)
    overlaps = []
    for r in range(0, rows, step):
        n = int(row_lens[r].item())
        if n <= 0:
            continue
        kk = min(int(k), n)
        av = a[r, :n].float()
        bv = b[r, :n].float()
        ai = set(torch.topk(av, kk, sorted=False).indices.cpu().tolist())
        bi = set(torch.topk(bv, kk, sorted=False).indices.cpu().tolist())
        overlaps.append(len(ai & bi) / kk)
    return {
        "sampled_rows": len(overlaps),
        "min": min(overlaps) if overlaps else 1.0,
        "mean": sum(overlaps) / len(overlaps) if overlaps else 1.0,
    }


def logits_parity_gate(
    ref: torch.Tensor,
    got: torch.Tensor,
    row_lens: torch.Tensor,
    *,
    topk: int = 512,
    max_abs_tol: float = 2e-3,
    min_topk_overlap: float = 1.0,
) -> dict:
    """Gate for FP32-order-only indexer logits parity."""
    if ref.shape != got.shape:
        return {
            "pass": False,
            "error": f"shape mismatch {tuple(ref.shape)} vs {tuple(got.shape)}",
        }
    cols = torch.arange(ref.shape[1], device=ref.device)[None, :]
    valid = cols < row_lens.to(torch.int64)[:, None]
    a = ref.float()
    b = got.float()
    fin = valid & torch.isfinite(a) & torch.isfinite(b)
    max_abs = 0.0
    if bool(fin.any()):
        max_abs = float((a[fin] - b[fin]).abs().max().item())
    both_finite = torch.isfinite(a) & torch.isfinite(b)
    same_special = (~both_finite) & (
        (a == b) | (torch.isnan(a) & torch.isnan(b))
    )
    nonfinite_mismatch = int((valid & ~(both_finite | same_special)).sum().item())
    overlap = topk_overlap(a, b, row_lens, topk)
    ok = (
        max_abs <= float(max_abs_tol)
        and nonfinite_mismatch == 0
        and overlap["min"] >= float(min_topk_overlap)
    )
    return {
        "max_abs": max_abs,
        "max_abs_tol": float(max_abs_tol),
        "topk_overlap": overlap,
        "nonfinite_mismatch": nonfinite_mismatch,
        "pass": bool(ok),
    }


__all__ = [
    "ds_indexer_kreuse_enabled",
    "install_ds_indexer_shim",
    "logits_parity_gate",
    "mqa_logits_kreuse",
    "mqa_logits_reference",
    "paged_mqa_logits_kreuse",
    "paged_mqa_logits_reference",
    "topk_overlap",
]
