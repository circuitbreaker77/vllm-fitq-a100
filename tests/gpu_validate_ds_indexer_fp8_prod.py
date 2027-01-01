#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""GPU validation gates for the default-off DS indexer and V4 unpack gates.

Run on one SM80 card (an otherwise idle card, SM clock pinned 1410 MHz, 175 W):

    CUDA_VISIBLE_DEVICES=0 python tests/gpu_validate_ds_indexer_fp8_prod.py \
        --out /path/validation.json

Gates (all must pass before any default flip; the production default stays
off):

1. DS indexer (MXFP4, H=32, top-512, 8 sources):
   * prefill G=8 K-reuse kernel vs upstream CuTe G=1: top-k overlap 1.0 on
     every sampled row and ``max_abs`` logits <= 2e-3 (FP32-order only;
     observed <= 9.8e-4);
   * mixed-``row_starts`` groups (in-kernel per-row fallback) pass the same
     gate; decode G=1 dynamic vs upstream paged CuTe passes the same gate;
   * optional graph timing gate: prefill speedup >=1.3x at ctx >= 34K.
2. DS 584-byte V4 CuTe unpack:
   * patched high-byte-PRMT + single-FMA unpack is bit-exact vs upstream on
     H16/H32 x tokens 443/1664/4096/1/6 (SWA 128 + compressed 512);
   * scale-code >=135 two-FMA fallback is bit-exact too.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from vllm_fitq import ds_indexer as idx  # noqa: E402
from vllm_fitq import ds_v4_unpack as v4  # noqa: E402

GATE_ENV_KEYS = (
    "VLLM_FITQ_DS_INDEXER_KREUSE",
    "VLLM_FITQ_DS_V4_UNPACK",
)


@contextlib.contextmanager
def _env(**values):
    saved = {k: os.environ.get(k) for k in GATE_ENV_KEYS}
    try:
        for k in GATE_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in values.items():
            if v is not None:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _stats(ts):
    if not ts:
        return None
    return {
        "n": len(ts),
        "median_ms": round(statistics.median(ts), 6),
        "mean_ms": round(statistics.mean(ts), 6),
        "min_ms": round(min(ts), 6),
        "max_ms": round(max(ts), 6),
    }


def _graph_bench(fn, *, inner=1, warmup=2, reps=6):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(inner):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) / inner)
    return _stats(ts)


def _gpu_snapshot():
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,power.limit,power.draw,clocks.sm,clocks.max.sm,"
                "clocks_event_reasons.active,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [line.strip() for line in out.strip().splitlines()]
    except Exception as exc:
        return [f"unavailable: {exc}"]


def _special_diff(a, b):
    a, b = a.cpu().float(), b.cpu().float()
    both_inf = torch.isinf(a) & torch.isinf(b) & (torch.sign(a) == torch.sign(b))
    fin = torch.isfinite(a) & torch.isfinite(b)
    d = torch.zeros_like(a)
    d[fin] = (a[fin] - b[fin]).abs()
    d[~(both_inf | fin)] = 1e9
    return float(d.max()) if d.numel() else 0.0


# ---------------------------------------------------------------------------
# 1. DS indexer gates (MXFP4 prefill G=8 and paged decode G=1)
# ---------------------------------------------------------------------------


def _make_indexer_inputs(device, ctx, rows, max_len, heads=32, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    n_keys = ctx + rows
    q_values = (torch.rand((rows, heads, 64), generator=g, device=device) * 256.0).floor().to(torch.uint8)
    q_scales = (torch.rand((rows, heads, 4), generator=g, device=device) * 9.0 + 122.0).floor().to(torch.uint8)
    weights = (torch.randn(rows, heads, generator=g, device=device) * 0.1).to(torch.float32)
    k_values = (torch.rand((n_keys, 64), generator=g, device=device) * 256.0).floor().to(torch.uint8)
    k_scales = (torch.rand((n_keys, 4), generator=g, device=device) * 9.0 + 122.0).floor().to(torch.uint8)
    ks = torch.zeros(rows, dtype=torch.int32, device=device)
    ke = (ctx + 1 + torch.arange(rows, dtype=torch.int32, device=device)).to(torch.int32)
    return q_values, q_scales, weights, k_values, k_scales, ks, ke


def _indexer_prefill_parity(device, args, orig_mqa):
    out = []
    for ctx in args.ctx:
        for rows in args.chunks:
            max_len = ctx + rows
            qv, qs, w, kv, kst, ks, ke = _make_indexer_inputs(
                device, ctx, rows, max_len, seed=(ctx * 131 + rows * 7) % (2**31 - 1)
            )
            entry = {"ctx": ctx, "rows": rows, "max_len": max_len}
            try:
                ref = orig_mqa(qv, qs, kv, kst, w, ks, ke, max_len)
                torch.cuda.synchronize()
                with _env(VLLM_FITQ_DS_INDEXER_KREUSE="1"):
                    idx.install_ds_indexer_shim(force=True)
                    got = idx.mqa_logits_kreuse(qv, qs, kv, kst, w, ks, ke, max_len, original=orig_mqa)
                torch.cuda.synchronize()
                lens = ke - ks
                entry["gate"] = idx.logits_parity_gate(
                    ref, got, lens, topk=args.topk, max_abs_tol=args.indexer_max_abs_tol
                )
                entry["pass"] = bool(entry["gate"]["pass"])
                if not args.skip_timing:
                    inner = 1

                    def run_ref():
                        orig_mqa(qv, qs, kv, kst, w, ks, ke, max_len)

                    def run_opt():
                        idx.mqa_logits_kreuse(qv, qs, kv, kst, w, ks, ke, max_len, original=orig_mqa)

                    # Compile both before graph capture.
                    run_ref()
                    run_opt()
                    torch.cuda.synchronize()
                    ref_ms = _graph_bench(run_ref, inner=inner, warmup=1, reps=args.graph_reps)["median_ms"]
                    opt_ms = _graph_bench(run_opt, inner=inner, warmup=1, reps=args.graph_reps)["median_ms"]
                    entry["upstream_ms"] = ref_ms
                    entry["opt_ms"] = opt_ms
                    entry["speedup_opt_vs_upstream"] = round(ref_ms / opt_ms, 4) if opt_ms else None
                del ref, got
            except Exception as exc:
                entry["error"] = repr(exc)
                entry["traceback"] = traceback.format_exc()[-1500:]
                entry["pass"] = False
            out.append(entry)
            print(
                "IDX",
                ctx,
                rows,
                "pass",
                entry.get("pass"),
                "max_abs",
                entry.get("gate", {}).get("max_abs"),
                "overlap",
                entry.get("gate", {}).get("topk_overlap", {}).get("min"),
                "speedup",
                entry.get("speedup_opt_vs_upstream"),
                flush=True,
            )
            del qv, qs, w, kv, kst, ks, ke
            torch.cuda.empty_cache()
    return out


def _indexer_mixed_ks_parity(device, args, orig_mqa):
    rows, heads, max_len = 64, 32, 2048
    qv, qs, w, kv, kst, ks, ke = _make_indexer_inputs(
        device, 1024, rows, max_len, heads=heads, seed=77
    )
    # Straddle 8-row groups at a request boundary: two requests with different
    # key starts and causal ends.
    starts = torch.tensor([0] * 28 + [512] * 36, dtype=torch.int32, device=device)
    ends = starts + torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    entry = {"rows": rows, "max_len": max_len}
    try:
        ref = orig_mqa(qv, qs, kv, kst, w, starts, ends, max_len)
        with _env(VLLM_FITQ_DS_INDEXER_KREUSE="1"):
            idx.install_ds_indexer_shim(force=True)
            got = idx.mqa_logits_kreuse(qv, qs, kv, kst, w, starts, ends, max_len, original=orig_mqa)
        torch.cuda.synchronize()
        entry["gate"] = idx.logits_parity_gate(
            ref, got, ends - starts, topk=args.topk, max_abs_tol=args.indexer_max_abs_tol
        )
        entry["pass"] = bool(entry["gate"]["pass"])
    except Exception as exc:
        entry["error"] = repr(exc)
        entry["traceback"] = traceback.format_exc()[-1500:]
        entry["pass"] = False
    print("IDX mixed-ks pass", entry.get("pass"), entry.get("gate", {}).get("max_abs"), flush=True)
    return entry


def _make_paged_cache(device, blocks, block_size, seed=3):
    g = torch.Generator(device=device).manual_seed(seed)
    # Each page: block_size * 64 value bytes, then block_size * 4 scale bytes.
    backing = torch.zeros((blocks, block_size * 68), dtype=torch.uint8, device=device)
    values = backing[:, : block_size * 64].reshape(blocks, block_size, 64)
    values.copy_((torch.rand(values.shape, generator=g, device=device) * 256.0).floor().to(torch.uint8))
    scales = backing[:, block_size * 64 :].reshape(blocks, block_size, 4)
    scales.copy_(
        (torch.rand(scales.shape, generator=g, device=device) * 9.0 + 122.0).floor().to(torch.uint8)
    )
    return backing.reshape(blocks, block_size * 68)


def _indexer_paged_parity(device, args, orig_paged):
    out = []
    block_size = 256
    for ctx in args.decode_ctx:
        for rows in args.decode_s:
            max_len = ctx + rows
            blocks = (max_len + block_size - 1) // block_size + 1
            cache = _make_paged_cache(device, blocks, block_size, seed=ctx + rows)
            g = torch.Generator(device=device).manual_seed(ctx * 17 + rows)
            heads = 32
            qv = (torch.rand((rows, heads, 64), generator=g, device=device) * 256.0).floor().to(torch.uint8)
            qs = (torch.rand((rows, heads, 4), generator=g, device=device) * 9.0 + 122.0).floor().to(torch.uint8)
            w = (torch.randn(rows, heads, generator=g, device=device) * 0.1).to(torch.float32)
            lens = torch.full((rows,), ctx + 1, dtype=torch.int32, device=device)
            block_table = torch.arange(blocks, dtype=torch.int32, device=device).repeat(rows, 1)
            entry = {"ctx": ctx, "rows": rows, "max_len": max_len, "blocks": blocks}
            try:
                # Use a 3-D page view [blocks, block_size, 68] for the plugin
                # shim's shape check and stride check.
                page_view = cache.view(torch.uint8).as_strided(
                    (blocks, block_size, 68), (block_size * 68, 68, 1)
                )
                ref = orig_paged(qv, qs, page_view, w, lens, block_table, 1, max_len)
                torch.cuda.synchronize()
                with _env(VLLM_FITQ_DS_INDEXER_KREUSE="1"):
                    idx.install_ds_indexer_shim(force=True)
                    got = idx.paged_mqa_logits_kreuse(
                        qv, qs, page_view, w, lens, block_table, 1, max_len, original=orig_paged
                    )
                torch.cuda.synchronize()
                entry["gate"] = idx.logits_parity_gate(
                    ref, got, lens, topk=args.topk, max_abs_tol=args.indexer_max_abs_tol
                )
                entry["pass"] = bool(entry["gate"]["pass"])
                if not args.skip_timing:
                    def run_ref():
                        orig_paged(qv, qs, page_view, w, lens, block_table, 1, max_len)

                    def run_opt():
                        idx.paged_mqa_logits_kreuse(
                            qv, qs, page_view, w, lens, block_table, 1, max_len, original=orig_paged
                        )

                    run_ref()
                    run_opt()
                    torch.cuda.synchronize()
                    ref_ms = _graph_bench(run_ref, inner=20 if rows <= 6 else 5, warmup=1, reps=args.graph_reps)["median_ms"]
                    opt_ms = _graph_bench(run_opt, inner=20 if rows <= 6 else 5, warmup=1, reps=args.graph_reps)["median_ms"]
                    entry["upstream_ms"] = ref_ms
                    entry["opt_ms"] = opt_ms
                    entry["speedup_opt_vs_upstream"] = round(ref_ms / opt_ms, 4) if opt_ms else None
                del ref, got, qv, qs, w, lens, block_table, cache
            except Exception as exc:
                entry["error"] = repr(exc)
                entry["traceback"] = traceback.format_exc()[-1500:]
                entry["pass"] = False
            out.append(entry)
            print(
                "IDX decode",
                ctx,
                rows,
                "pass",
                entry.get("pass"),
                "max_abs",
                entry.get("gate", {}).get("max_abs"),
                "overlap",
                entry.get("gate", {}).get("topk_overlap", {}).get("min"),
                flush=True,
            )
            torch.cuda.empty_cache()
    return out


def _indexer_speed_gate(prefill_rows):
    rows = [r for r in prefill_rows if r.get("ctx", 0) >= 34000 and r.get("speedup_opt_vs_upstream")]
    return {
        "prefill_speedup_ge_1_3x_at_ge_34k": bool(rows) and all(
            r["speedup_opt_vs_upstream"] >= 1.3 for r in rows
        ),
        "min_speedup": min((r["speedup_opt_vs_upstream"] for r in rows), default=None),
    }


# ---------------------------------------------------------------------------
# 2. DS 584-byte V4 CuTe unpack gate
# ---------------------------------------------------------------------------


def _make_v4_cache(device, blocks, block_size, seed, scale_code=None):
    g = torch.Generator(device=device).manual_seed(seed)
    page_bytes = block_size * 584
    backing = torch.zeros((blocks * page_bytes,), dtype=torch.uint8, device=device)
    for b in range(blocks):
        page = backing[b * page_bytes : (b + 1) * page_bytes]
        vals = page[: block_size * 576].view(block_size, 576)
        vals[:, :448] = torch.randint(
            0, 127, (block_size, 448), dtype=torch.uint8, generator=g, device=device
        )
        rope = (torch.randn(block_size, 64, generator=g, device=device) * 0.03).to(torch.bfloat16)
        vals[:, 448:] = rope.view(torch.uint8)
        scales = page[block_size * 576 :].view(block_size, 8)
        if scale_code is None:
            scales[:, :7] = (
                torch.rand((block_size, 7), generator=g, device=device) * 9.0 + 122.0
            ).floor().to(torch.uint8)
        else:
            scales[:, :7] = scale_code
        scales[:, 7] = 0
    return torch.as_strided(
        backing, size=(blocks, block_size, 584), stride=(page_bytes, 584, 1)
    )


def _make_v4_case(device, tokens, heads, seed, scale_code=None):
    g = torch.Generator(device=device).manual_seed(seed)
    blocks, block_size = 16, 128
    swa_cache = _make_v4_cache(device, blocks, block_size, seed + 1, scale_code)
    cmp_cache = _make_v4_cache(device, blocks, block_size, seed + 2, scale_code)
    q = (torch.randn(tokens, heads, 512, generator=g, device=device) * 0.03).to(torch.bfloat16)
    sink = (torch.randn(heads, generator=g, device=device) * 0.1).to(torch.float32)
    positions = torch.randint(0, 63, (tokens,), generator=g, device=device).to(torch.int64)
    cos_sin = torch.randn(64, 64, generator=g, device=device).to(torch.float32)
    total = blocks * block_size
    swa_idx = torch.randint(0, total, (tokens, 128), dtype=torch.int32, generator=g, device=device)
    cmp_idx = torch.randint(0, total, (tokens, 512), dtype=torch.int32, generator=g, device=device)
    swa_lens = torch.full((tokens,), 128, dtype=torch.int32, device=device)
    cmp_lens = torch.full((tokens,), 512, dtype=torch.int32, device=device)
    return (
        q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens,
        sink, 0.125, positions, cos_sin,
    )


def _v4_unpack_gate(device, args):
    try:
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla as sm
    except Exception as exc:
        return {"pass": False, "error": f"upstream sparse_mla not importable: {exc}"}
    cases = []
    for h in args.heads:
        for t in args.seq:
            cases.append((h, t, "seq", None))
        for t in args.decode_s:
            cases.append((h, t, "decode", None))
    # Two-FMA fallback path: scale code 135 and 200.
    cases.append((16, 64, "seq_fallback_135", 135))
    cases.append((16, 64, "seq_fallback_200", 200))
    payload = {"cases": [], "pass": True}
    baselines = []
    # First pass: baseline outputs with the unpatched upstream codec.
    for ci, (heads, tokens, kind, scale_code) in enumerate(cases):
        data = _make_v4_case(device, tokens, heads, 200 + 17 * ci, scale_code)
        q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale, positions, cos_sin = data
        out_base = torch.empty_like(q)
        entry = {"heads": heads, "tokens": tokens, "kind": kind, "scale_code": scale_code}
        try:
            sm.sparse_mla(
                q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens,
                sink, scale, positions, cos_sin, out_base, v4_records=True,
            )
            torch.cuda.synchronize()
            entry["pass"] = True
            baselines.append(out_base.cpu().clone())
        except Exception as exc:
            entry["error"] = repr(exc)
            entry["traceback"] = traceback.format_exc()[-1500:]
            entry["pass"] = False
            baselines.append(None)
        payload["cases"].append(entry)
        del data, out_base
        torch.cuda.empty_cache()
    # Install the optimized codec once, then compare every case bit-for-bit.
    with _env(VLLM_FITQ_DS_V4_UNPACK="1"):
        v4.install_ds_v4_unpack(force=True)
    for ci, (heads, tokens, kind, scale_code) in enumerate(cases):
        entry = payload["cases"][ci]
        if not entry.get("pass", False):
            payload["pass"] = False
            continue
        data = _make_v4_case(device, tokens, heads, 200 + 17 * ci, scale_code)
        q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale, positions, cos_sin = data
        out_opt = torch.empty_like(q)
        try:
            sm.sparse_mla(
                q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens,
                sink, scale, positions, cos_sin, out_opt, v4_records=True,
            )
            torch.cuda.synchronize()
            base_cpu = baselines[ci]
            opt_cpu = out_opt.cpu()
            entry["exact"] = bool(
                torch.equal(base_cpu.view(torch.int16), opt_cpu.view(torch.int16))
            )
            entry["max_abs"] = 0.0 if entry["exact"] else _special_diff(base_cpu, opt_cpu)
            entry["pass"] = entry["exact"]
        except Exception as exc:
            entry["error"] = repr(exc)
            entry["traceback"] = traceback.format_exc()[-1500:]
            entry["pass"] = False
        payload["pass"] = payload["pass"] and entry["pass"]
        print("V4", heads, tokens, kind, "pass", entry.get("pass"), "exact", entry.get("exact"), flush=True)
        del data, out_opt
        baselines[ci] = None
        torch.cuda.empty_cache()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--heads", default="16,32")
    parser.add_argument("--seq", default="443,1664,4096")
    parser.add_argument("--decode-s", default="1,6")
    parser.add_argument("--ctx", default="4096,34000,169000,250000")
    parser.add_argument("--chunks", default="512,2048")
    parser.add_argument("--decode-ctx", default="4096,250000")
    parser.add_argument("--graph-reps", type=int, default=4)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--indexer-max-abs-tol", type=float, default=2e-3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--speed-report-only", action="store_true",
                        help="record raw speedups but do not fail pass on "
                             "speed thresholds (gate policy 2026-12-31)")
    args = parser.parse_args()
    args.heads = [int(x) for x in args.heads.split(",")]
    args.seq = [int(x) for x in args.seq.split(",")]
    args.decode_s = [int(x) for x in args.decode_s.split(",")]
    args.ctx = [int(x) for x in args.ctx.split(",")]
    args.chunks = [int(x) for x in args.chunks.split(",")]
    args.decode_ctx = [int(x) for x in args.decode_ctx.split(",")]
    if args.quick:
        args.ctx = [4096, 34000]
        args.chunks = [512]
        args.decode_ctx = [4096]
        args.seq = [443]
        args.decode_s = [1]
        args.graph_reps = 2

    device = torch.device("cuda")
    torch.cuda.init()
    payload = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "args": vars(args),
        "speed_report_only": bool(args.speed_report_only),
        "gpu_snapshot_before": _gpu_snapshot(),
    }
    # Default-off gate checks (production default unchanged).
    with _env():
        payload["default_off"] = {
            "ds_indexer": idx.ds_indexer_kreuse_enabled(),
            "ds_v4_unpack": v4.ds_v4_unpack_enabled(),
        }
    payload["default_off_pass"] = not any(payload["default_off"].values())

    # Capture upstream indexer entry points before installing the shim.
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        mqa_logits as upstream_indexer,
    )

    orig_mqa = upstream_indexer.mqa_logits
    orig_paged = upstream_indexer.paged_mqa_logits

    payload["indexer"] = {
        "prefill": _indexer_prefill_parity(device, args, orig_mqa),
        "mixed_ks": _indexer_mixed_ks_parity(device, args, orig_mqa),
        "decode": _indexer_paged_parity(device, args, orig_paged),
    }
    payload["indexer"]["speed_gate"] = (
        {"skipped": True}
        if args.skip_timing
        else _indexer_speed_gate(payload["indexer"]["prefill"])
    )
    payload["indexer"]["pass"] = bool(
        all(r.get("pass", False) for r in payload["indexer"]["prefill"])
        and payload["indexer"]["mixed_ks"].get("pass", False)
        and all(r.get("pass", False) for r in payload["indexer"]["decode"])
        and (args.speed_report_only
             or payload["indexer"]["speed_gate"].get("prefill_speedup_ge_1_3x_at_ge_34k", True))
    )

    payload["ds_v4_unpack"] = _v4_unpack_gate(device, args)
    payload["gpu_snapshot_after"] = _gpu_snapshot()
    payload["pass"] = bool(
        payload["default_off_pass"]
        and payload["indexer"]["pass"]
        and payload["ds_v4_unpack"]["pass"]
    )
    Path(args.out).write_text(json.dumps(payload, indent=1))
    print(
        "DS INDEXER VALIDATION",
        "pass=",
        payload["pass"],
        "indexer=",
        payload["indexer"]["pass"],
        "ds_v4_unpack=",
        payload["ds_v4_unpack"]["pass"],
        flush=True,
    )
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
