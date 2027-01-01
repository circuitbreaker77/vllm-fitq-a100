#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Dense FITQ linear shape/dispatch microbench (one GPU card).

Times the raw C++ linear op (also used by FitqLinearMethod.apply on eager
calls) against the public custom_op wrapper for chosen (N, K) shapes and row
counts, and checks their outputs are identical.  Use this after rebuilding
_fitqk.so to validate large-batch block-shape selection and eager dispatch
without booting a model:

    python tests/bench_linear_shapes.py
    python tests/bench_linear_shapes.py --shapes 5632x1280,5632x1536 --rows 512,3328

Options: --rows/--shapes/--warmup/--reps/--inner/--device.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_fitq import quant  # noqa: E402
from vllm_fitq.tp import quads  # noqa: E402

W_T3 = 24
FITQ_UNIT = 0.02089974470436573
ROT_IN = 128
ROT_OUT = 128


def _parse_shape(text: str) -> tuple[int, int]:
    n, _, k = text.lower().partition("x")
    if not _:
        raise argparse.ArgumentTypeError(f"expected NxK, got {text!r}")
    return int(n), int(k)


def _make_weights(n: int, k: int, device: str, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    raw = torch.randint(-(2**31), 2**31 - 1, (n // 16, k // 16, W_T3),
                        dtype=torch.int32, device=device, generator=gen)
    w = quads(raw).contiguous()
    s_row = (torch.rand(n, dtype=torch.float32, device=device, generator=gen) * 0.02 + 0.005).to(torch.float16)
    out_signs = torch.randint(-(2**31), 2**31 - 1, ((n + 31) // 32,), dtype=torch.int32,
                              device=device, generator=gen)
    sign_in = torch.randint(-(2**31), 2**31 - 1, ((k + 31) // 32,), dtype=torch.int32,
                            device=device, generator=gen)
    return w, s_row, out_signs, sign_in


def _timed(fn, *, warmup: int, reps: int, inner: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(inner):
            fn()
        e1.record()
        torch.cuda.synchronize()
        samples.append(e0.elapsed_time(e1) / inner)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shapes", default="5632x1280,5632x1536,1536x5632,15360x5632",
                        help="comma-separated NxK matrices (default includes short-K and narrow-N cases)")
    parser.add_argument("--rows", default="512,1024,3328,4032", help="comma-separated row counts")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("CUDA is not available; run on one free GPU card")
    shapes = [_parse_shape(x.strip()) for x in args.shapes.split(",") if x.strip()]
    rows_list = [int(x) for x in args.rows.split(",") if x.strip()]
    code = quant.KERNEL_CODES.index("t3")
    for s_idx, (n, k) in enumerate(shapes):
        if n % 16 or k % 16:
            raise SystemExit(f"shape {n}x{k}: N and K must be multiples of 16")
        w, s_row, out_signs, sign_in = _make_weights(n, k, args.device, args.seed + s_idx * 17)
        for rows in rows_list:
            x = torch.randn(rows, k, dtype=torch.bfloat16, device=args.device)
            call_args = (x, [w], [s_row], [out_signs], sign_in, [code], [FITQ_UNIT],
                         [ROT_OUT], ROT_IN, [0], n, False)
            raw = lambda: quant._linear_eager(*call_args)
            custom = lambda: quant.fitq_linear(*call_args)
            y_raw, y_custom = raw(), custom()
            torch.cuda.synchronize()
            equal = torch.equal(y_raw, y_custom)
            raw_ms = _timed(raw, warmup=args.warmup, reps=args.reps, inner=args.inner)
            custom_ms = _timed(custom, warmup=args.warmup, reps=args.reps, inner=args.inner)
            print(f"{n}x{k} rows={rows} raw_ms={raw_ms:.4f} custom_ms={custom_ms:.4f} "
                  f"raw_eq_custom={equal}", flush=True)
            del x, y_raw, y_custom
        del w, s_row, out_signs, sign_in
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
