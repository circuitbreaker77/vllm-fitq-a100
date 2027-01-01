#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""MoE microbench: current plugin path vs workspace/route-fusion/small-tile prototypes.

Runs on one GPU card (use an otherwise idle card).  Measures:
  * real Flash ReLU2 experts on layers 5, 9 and 45 (plugin FitqMoEMethod loader),
  * the DS-shaped gated preset (384 experts, top-6, gate_up 4608x5120, down 5120x2304),
at M = 1,2,4,6,8,12,16,24,32,48 and 512,1024,2048.

For every config/variant it records bit-exact parity against the current plugin
raw op, direct (eager) and CUDA-graph back-to-back timings, host enqueue time,
and optional per-kernel profiles.  The prototype op lives in the plugin
(kernels/experts.cu: experts_variant / experts_workspace_bytes).

CPU self-test (no GPU):  CUDA_VISIBLE_DEVICES="" python tests/bench_fitq_moe_shapes.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_fitq import quant as pquant  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.tp import quads  # noqa: E402

FLASH_D_MODEL = 1536
FLASH_EXPERTS = 512
FLASH_TOPK = 10
FLASH_CLAMP = 16.0
W_T3 = 24
C256_T3 = 32347
FITQ_UNIT = 0.02089974470436573
T3_CODE = pquant.KERNEL_CODES.index("t3")

# Mirror of the prototype flag bits in kernels/experts.cu (kept local so a --dump-ref
# run can also import the pre-prototype plugin source).
FLAG_ROUTE_FUSION = 1
FLAG_SMALL_TILE = 2
FLAG_ADAPTIVE_RELU2 = 4
FLAG_ALLOC_OUT = 8
FLAG_SMALL_LB4 = 16

DEFAULT_MODEL_DIR = os.environ.get("FITQ_TEST_MISTRAL_DIR", "")
DEFAULT_MANIFEST = DEFAULT_MODEL_DIR + "/fitq_t3/manifest.json" if DEFAULT_MODEL_DIR else ""
DEFAULT_MS = "1,2,4,6,8,12,16,24,32,48,512,1024,2048"

PRESETS = {
    "ds": dict(D=5120, E=384, topk=6, I=2304, limit=10.0),
}

# Named variants: (flags, act_warps, slice_target, rows_override).
VARIANT_PRESETS: Dict[str, Tuple[int, int, int, int]] = {
    "reuse": (0, 0, 0, 0),
    "alloc_out": (FLAG_ALLOC_OUT, 0, 0, 0),
    "route_fuse": (FLAG_ROUTE_FUSION, 0, 0, 0),
    "small_tile": (FLAG_SMALL_TILE, 0, 0, 0),
    "adaptive_relu2": (FLAG_ADAPTIVE_RELU2, 0, 0, 0),
    "small_lb4": (FLAG_SMALL_TILE | FLAG_SMALL_LB4, 0, 0, 0),
    "combined": (FLAG_ROUTE_FUSION | FLAG_SMALL_TILE | FLAG_ADAPTIVE_RELU2, 0, 0, 0),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_csv_ints(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip() != ""]


def parse_csv_strs(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip() != ""]


def parse_specs(text: str) -> Dict[str, Tuple[int, int, int, int]]:
    """--specs name=flags,act_warps,slice_target,rows_override;..."""
    out: Dict[str, Tuple[int, int, int, int]] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, rest = part.partition("=")
        vals = [int(x) for x in rest.split(",")] if rest else []
        vals = (vals + [0, 0, 0, 0])[:4]
        out[name.strip()] = tuple(vals)  # type: ignore[assignment]
    return out


# ---------------------------------------------------------------------------
# Parity and timing helpers
# ---------------------------------------------------------------------------

def compare_tensors(ref: torch.Tensor, got: torch.Tensor) -> Dict[str, Any]:
    if ref.shape != got.shape:
        return {"bit_exact": False, "shape_ref": list(ref.shape), "shape_got": list(got.shape)}
    a = ref.detach().float()
    b = got.detach().float()
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    diff = (a - b).abs()
    ref_norm = float(a.norm().item())
    rel_l2 = float(diff.norm().item() / max(ref_norm, 1e-12))
    return {
        "bit_exact": bool(torch.equal(ref, got)),
        "finite": finite,
        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
        "rel_l2": rel_l2,
        "shape_ref": list(ref.shape),
    }


def _stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {}
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "stdev": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "samples": [round(float(v), 6) for v in values],
    }


def _capture_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    keep = []
    with torch.cuda.graph(g, stream=s):
        keep.append(fn())
    torch.cuda.synchronize()
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    return g, keep


def time_variants(fns: Dict[str, Any], *, m: int, reps: int, inner_direct: int, inner_host: int,
                  graphs: bool, graph_reps: int, graph_reps_prefill: int) -> Dict[str, Any]:
    names = list(fns)
    for fn in fns.values():
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    direct: Dict[str, List[float]] = {n: [] for n in names}
    for rep in range(reps):
        order = names[rep % len(names):] + names[:rep % len(names)]
        for n in order:
            fn = fns[n]
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(inner_direct):
                fn()
            e1.record()
            torch.cuda.synchronize()
            direct[n].append(float(e0.elapsed_time(e1)) / inner_direct)
    host_us: Dict[str, float] = {}
    for n in names:
        fn = fns[n]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(inner_host):
            fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        host_us[n] = (t1 - t0) / inner_host * 1e6
    out: Dict[str, Any] = {
        "direct": {n: _stats(v) for n, v in direct.items()},
        "host_us": host_us,
    }
    if graphs:
        captured: Dict[str, Any] = {}
        graph_error: Dict[str, str] = {}
        for n, fn in fns.items():
            try:
                captured[n] = _capture_graph(fn)
            except Exception as exc:  # capture failure is recorded, not fatal
                torch.cuda.synchronize()
                graph_error[n] = repr(exc)
        graph_times: Dict[str, List[float]] = {n: [] for n in captured}
        inner_g = graph_reps if m <= 48 else graph_reps_prefill
        if captured:
            gnames = list(captured)
            for rep in range(reps):
                order = gnames[rep % len(gnames):] + gnames[:rep % len(gnames)]
                for n in order:
                    g = captured[n][0]
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(inner_g):
                        g.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    graph_times[n].append(float(e0.elapsed_time(e1)) / inner_g)
            out["graph"] = {n: _stats(v) for n, v in graph_times.items()}
        out["graph_ok"] = {n: (n in captured) for n in names}
        if graph_error:
            out["graph_error"] = graph_error
        captured.clear()
        del captured
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    else:
        out["graph_ok"] = {n: False for n in names}
    return out


def _event_us(evt) -> float:
    for attr in ("self_device_time_total", "cuda_time_total", "device_time_total"):
        val = getattr(evt, attr, None)
        if val is not None:
            return float(val)
    return 0.0


_STAGE_PATTERNS = [
    ("route+convert", ("route_convert",)),
    ("route", ("route",)),
    ("input_convert", ("convert_row", "convert_regs", "convert<", "convert_input", "had_quant", "hadamard", "quant")),
    ("multiply", ("small", "multiply_experts", "gemv", "gemm")),
    ("activate", ("activate", "swiglu")),
    ("combine", ("add_up", "combine")),
]


def classify_kernel(name: str) -> str:
    low = name.lower()
    for stage, pats in _STAGE_PATTERNS:
        if any(p in low for p in pats):
            return stage
    return "other"


def profile_kernels(fn, *, reps: int = 10) -> Dict[str, Any]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    kernels = []
    stage_us: Dict[str, float] = {}
    total = 0.0
    for evt in prof.key_averages():
        dt = _event_us(evt)
        if dt <= 0:
            continue
        per_call = dt / reps
        name = getattr(evt, "key", "?")
        stage = classify_kernel(name)
        total += per_call
        stage_us[stage] = stage_us.get(stage, 0.0) + per_call
        kernels.append({"name": name, "stage": stage, "count_per_call": float(getattr(evt, "count", 0)) / reps,
                        "us_per_call": per_call})
    kernels.sort(key=lambda x: -x["us_per_call"])
    return {"total_kernel_us_per_call": total,
            "stage_us_per_call": {k: round(v, 2) for k, v in sorted(stage_us.items())},
            "kernels": kernels[:20], "reps": reps}


# ---------------------------------------------------------------------------
# Inputs and weights
# ---------------------------------------------------------------------------

def make_moe_inputs(m: int, d: int, topk: int, n_experts: int, device: str, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    x = (torch.randn(m, d, dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.bfloat16).contiguous()
    logits = torch.rand(m, n_experts, dtype=torch.float32, device=device, generator=gen)
    ids = logits.topk(topk, dim=-1).indices.to(torch.int32).contiguous()
    w = torch.softmax(torch.randn(m, topk, dtype=torch.float32, device=device, generator=gen), dim=-1).contiguous()
    return x, ids, w


def _gen_int32(shape, device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return torch.randint(-(2**31), 2**31 - 1, tuple(shape), dtype=torch.int32, device=device, generator=gen).contiguous()


def _gen_scales(n: int, device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return (torch.rand(n, dtype=torch.float32, device=device, generator=gen) * 0.02 + 0.005).to(torch.float16).contiguous()


def _quads_batched(w: torch.Tensor) -> torch.Tensor:
    """Vectorised plugin quads() for w [E, N/16, K/16, W] int32."""
    E, n, tiles, words = w.shape
    pad = (-tiles) % 4
    if pad:
        w = torch.nn.functional.pad(w, (0, 0, 0, pad))
    return w.view(E, n, -1, 4, words).transpose(3, 4).contiguous()


def build_ds_preset(preset: str, device: str, seed: int) -> Dict[str, Any]:
    cfg = PRESETS[preset]
    D, E, topk, I, limit = cfg["D"], cfg["E"], cfg["topk"], cfg["I"], cfg["limit"]
    n1 = 2 * I
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    print(f"[ds] building synthetic {preset}: D={D} E={E} topk={topk} up={n1}x{D} down={D}x{I}", flush=True)
    w1_raw = torch.randint(-(2**31), 2**31 - 1, (E, n1 // 16, D // 16, W_T3), dtype=torch.int32, device=device, generator=gen)
    w2_raw = torch.randint(-(2**31), 2**31 - 1, (E, D // 16, I // 16, W_T3), dtype=torch.int32, device=device, generator=gen)
    w1_quads = _quads_batched(w1_raw).contiguous()
    w2_quads = _quads_batched(w2_raw).contiguous()
    q0 = quads(w1_raw[0].clone())
    if not torch.equal(q0, w1_quads[0]):
        raise RuntimeError("vectorised quads mismatch with plugin quads()")
    del q0, w1_raw, w2_raw
    s_row_1 = _gen_scales(E * n1, device, seed + 1).view(E, n1).contiguous()
    s_row_2 = _gen_scales(E * D, device, seed + 2).view(E, D).contiguous()
    shared_sign = _gen_int32((max(1, (D + 31) // 32),), device, seed + 3)
    sign_down = _gen_int32((E, I // 32), device, seed + 4).contiguous()
    out_sign_1 = _gen_int32((E, n1 // 32), device, seed + 5).contiguous()
    out_sign_2 = _gen_int32((E, D // 32), device, seed + 6).contiguous()
    table = bytearray()
    w1_base = int(w1_quads.data_ptr())
    w2_base = int(w2_quads.data_ptr())
    s1_base = int(s_row_1.data_ptr())
    s2_base = int(s_row_2.data_ptr())
    os1_base = int(out_sign_1.data_ptr())
    os2_base = int(out_sign_2.data_ptr())
    sd_base = int(sign_down.data_ptr())
    shared_sign_ptr = int(shared_sign.data_ptr())
    w1_stride = int(w1_quads[0].numel()) * 4
    w2_stride = int(w2_quads[0].numel()) * 4
    for e in range(E):
        table += struct.pack("<4Qf3i", w1_base + e * w1_stride, s1_base + e * n1 * 2,
                             os1_base + e * (n1 // 32) * 4, shared_sign_ptr, FITQ_UNIT, T3_CODE, 128, 128)
        table += struct.pack("<4Qf3i", w2_base + e * w2_stride, s2_base + e * D * 2,
                             os2_base + e * (D // 32) * 4, sd_base + e * (I // 32) * 4, FITQ_UNIT, T3_CODE, 128, 128)
    table_t = torch.frombuffer(bytes(table), dtype=torch.int64).view(E, 2, 6).to(device=device).contiguous()
    return {
        "name": preset, "D": D, "E": E, "topk": topk, "I": I, "limit": limit,
        "table": table_t, "sign_in": shared_sign, "rot_in": 128, "intermediate": I,
        "act": pquant.ACTIVATIONS["silu_clamp"], "gate_limit": limit, "up_limit": limit,
        "blocks": False, "keep": (w1_quads, w2_quads, s_row_1, s_row_2, shared_sign,
                                  sign_down, out_sign_1, out_sign_2, table_t),
        "pool_bytes": int((w1_quads.numel() + w2_quads.numel()) * 4),
    }


def load_plugin_flash_layer(layer_key: str, max_I: int, plugin_file: FitqFile) -> Dict[str, Any]:
    base = f"layers.{layer_key}.experts"
    moe = NS(
        moe_parallel_config=NS(tp_size=1, tp_rank=0, ep_size=1, dp_size=1, pcp_size=1, sp_size=1, use_ep=False),
        num_experts=FLASH_EXPERTS,
        activation=NS(value="clamped_relu2_no_mul"),
        has_bias=False,
        swiglu_limit=0.0,
        activation_clamped_relu2_limit=FLASH_CLAMP,
    )
    method = pquant.FitqMoEMethod(plugin_file, base, moe)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    with torch.device("cuda"):
        method.create_weights(layer, FLASH_EXPERTS, FLASH_D_MODEL, max_I, torch.bfloat16)
    layer = layer.to("cuda")
    method.load(layer)
    return {
        "name": f"flash_L{layer_key}", "D": FLASH_D_MODEL, "E": FLASH_EXPERTS, "topk": FLASH_TOPK,
        "I": int(method.intermediate), "table": layer.fitq_table, "sign_in": layer.fitq_sign_in,
        "rot_in": int(method.rot_in), "intermediate": int(method.intermediate),
        "act": pquant.ACTIVATIONS[method.act[0]], "gate_limit": float(method.act[1]), "up_limit": float(method.act[2]),
        "blocks": bool(plugin_file.block > 0), "keep": (layer.fitq_pool, layer.fitq_table, layer.fitq_sign_in),
        "pool_bytes": int(layer.fitq_pool.numel()),
    }


# ---------------------------------------------------------------------------
# Per-layer bench
# ---------------------------------------------------------------------------

def collect_refs(layer: Dict[str, Any], args, ops, ms: List[int]) -> Dict[str, torch.Tensor]:
    D, E, topk = layer["D"], layer["E"], layer["topk"]
    out: Dict[str, torch.Tensor] = {}
    for m in ms:
        x, ids, w = make_moe_inputs(m, D, topk, E, "cuda", seed=args.seed + m * 131 + E)
        ref = ops.experts(x, ids, w, layer["table"], layer["sign_in"], layer["rot_in"], layer["intermediate"],
                          layer["act"], layer["gate_limit"], layer["up_limit"], layer["blocks"])
        torch.cuda.synchronize()
        out[f"{layer['name']}|M={m}"] = ref.detach().cpu().clone()
        print(f"[ref] {layer['name']} M={m} {tuple(ref.shape)} bit-hash={hashlib.sha256(ref.detach().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}", flush=True)
        del x, ids, w, ref
        gc.collect()
        torch.cuda.empty_cache()
    return out


def bench_layer(layer: Dict[str, Any], args, ops, variants: Dict[str, Tuple[int, int, int, int]]) -> Dict[str, Any]:
    D, E, topk, I = layer["D"], layer["E"], layer["topk"], layer["I"]
    table, sign_in = layer["table"], layer["sign_in"]
    rot_in, intermediate = layer["rot_in"], layer["intermediate"]
    act, gl, ul, blocks = layer["act"], layer["gate_limit"], layer["up_limit"], layer["blocks"]
    pool = layer["keep"][0]
    old_refs: Dict[str, torch.Tensor] = {}
    if args.old_ref and Path(args.old_ref).is_file():
        old_refs = torch.load(args.old_ref, map_location="cpu", weights_only=True)
    out: Dict[str, Any] = {"D": D, "E": E, "topk": topk, "I": intermediate, "act": act,
                           "pool_bytes": layer["pool_bytes"], "configs": {}}
    for m in args.ms_parsed:
        x, ids, w = make_moe_inputs(m, D, topk, E, "cuda", seed=args.seed + m * 131 + E)
        # Reference: the current raw plugin op (same C++ kernel path as fitq_experts minus Python wrapper).
        ref = ops.experts(x, ids, w, table, sign_in, rot_in, intermediate, act, gl, ul, blocks)
        torch.cuda.synchronize()
        old_ref_check = None
        old_key = f"{layer['name']}|M={m}"
        if old_key in old_refs:
            old_ref_check = compare_tensors(old_refs[old_key].to(ref.device), ref)
        fns: Dict[str, Any] = {}
        fns["custom"] = lambda x=x, ids=ids, w=w: pquant.fitq_experts(
            x, ids, w, pool, table, sign_in, rot_in, intermediate, act, gl, ul, blocks)
        fns["raw"] = lambda x=x, ids=ids, w=w: ops.experts(
            x, ids, w, table, sign_in, rot_in, intermediate, act, gl, ul, blocks)
        ws_cache: Dict[str, torch.Tensor] = {}
        out_cache: Dict[str, torch.Tensor] = {}
        parity: Dict[str, Any] = {}

        def make_reuse(fn_name: str, flags: int, act_warps: int, slice_target: int, rows_override: int):
            ws_bytes = pquant.experts_workspace_bytes(m, D, intermediate, topk, E, act, blocks, flags,
                                                      act_warps, slice_target, rows_override)
            ws = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
            ws_cache[fn_name] = ws
            o = torch.empty_like(x)
            out_cache[fn_name] = o

            def fn():
                return ops.experts_variant(x, ids, w, table, sign_in, rot_in, intermediate, act, gl, ul, blocks,
                                           flags, act_warps, slice_target, rows_override, o, ws)
            return fn

        for name, (flags, aw, st, ro) in variants.items():
            fns[name] = make_reuse(name, flags, aw, st, ro)
        # Parity first: bit-exact against the current raw op.
        for name, fn in fns.items():
            got = fn()
            torch.cuda.synchronize()
            parity[name] = compare_tensors(ref, got)
            del got
        torch.cuda.synchronize()
        inner_direct = args.inner_decode if m <= 48 else args.inner_prefill
        inner_host = args.inner_host_decode if m <= 48 else args.inner_host_prefill
        reps = args.reps_decode if m <= 48 else args.reps_prefill
        timing = time_variants(fns, m=m, reps=reps, inner_direct=inner_direct, inner_host=inner_host,
                               graphs=args.graph_max_m > 0 and m <= args.graph_max_m,
                               graph_reps=args.graph_reps, graph_reps_prefill=args.graph_reps_prefill)
        rec: Dict[str, Any] = {"parity": parity, **timing}
        if old_ref_check is not None:
            rec["baseline_vs_old_ref"] = old_ref_check
        if args.profile and m in args.profile_ms_parsed:
            prof: Dict[str, Any] = {}
            prof_names = args.profile_variants_parsed or ["raw"]
            for name in prof_names:
                if name == "raw":
                    prof[name] = profile_kernels(fns["raw"], reps=args.profile_reps if m <= 48 else max(1, args.profile_reps // 3))
                elif name in fns:
                    prof[name] = profile_kernels(fns[name], reps=args.profile_reps if m <= 48 else max(1, args.profile_reps // 3))
            rec["profile"] = prof
        out["configs"][str(m)] = rec
        base_d = timing["direct"]["custom"]["median"] if "custom" in timing["direct"] else float("nan")
        base_g = (timing.get("graph", {}).get("custom", {}) or {}).get("median", float("nan"))
        line = [f"[{layer['name']}] M={m}"]
        for name in fns:
            d = timing["direct"][name]["median"]
            g = (timing.get("graph", {}).get(name, {}) or {}).get("median")
            ok = parity[name]["bit_exact"]
            line.append(f"{name}: d={d*1000:.1f}us g={g*1000:.1f}us exact={ok}" if g is not None else f"{name}: d={d*1000:.1f}us exact={ok}")
        print(" ".join(line), flush=True)
        del x, ids, w, ref, fns, ws_cache, out_cache
        gc.collect()
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test(args) -> None:
    print(f"self-test: python={sys.version.split()[0]} torch={torch.__version__} "
          f"cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')} host={platform.node()}")
    a = torch.randn(17, 23, dtype=torch.bfloat16)
    c = compare_tensors(a, a.clone())
    assert c["bit_exact"] and c["rel_l2"] == 0.0, c
    b = a.clone()
    b[0, 0] = b[0, 0] + 1.0
    c2 = compare_tensors(a, b)
    assert not c2["bit_exact"] and c2["rel_l2"] > 0, c2
    print("parity helper OK")
    ops = pquant.ops()
    m, d, inner, topk, n, act = 4, 5120, 2304, 6, 384, 1
    base = pquant.experts_workspace_bytes(m, d, inner, topk, n, act, False, 0, 0, 0, 0)
    sliced = pquant.experts_workspace_bytes(m, d, inner, topk, n, act, False, 0, 0, 1800, 0)
    assert base > 0 and sliced > base, (base, sliced)
    base512 = pquant.experts_workspace_bytes(512, d, inner, topk, n, act, False, 0, 0, 0, 0)
    rows8 = pquant.experts_workspace_bytes(512, d, inner, topk, n, act, False, 0, 0, 0, 8)
    rows32 = pquant.experts_workspace_bytes(512, d, inner, topk, n, act, False, 0, 0, 0, 32)
    assert rows8 > base512 and rows32 < base512, (rows8, base512, rows32)
    work = pquant.experts_workspace_bytes(2048, d, inner, topk, n, act, False, 0, 0, 0, 0)
    assert work > base, (base, work)
    print(f"workspace bytes OK: M4={base} M4_slice1800={sliced} M512={base512} rows8={rows8} rows32={rows32} M2048={work}")
    # If CUDA is visible, check exactness of the variant against raw on a tiny synthetic table.
    if torch.cuda.is_available():
        layer = build_ds_preset("ds", "cuda", args.seed + 7001)
        x, ids, w = make_moe_inputs(1, layer["D"], layer["topk"], layer["E"], "cuda", seed=7)
        ref = ops.experts(x, ids, w, layer["table"], layer["sign_in"], layer["rot_in"], layer["intermediate"],
                          layer["act"], layer["gate_limit"], layer["up_limit"], False)
        for flags in (0, FLAG_ROUTE_FUSION, FLAG_SMALL_TILE):
            nb = pquant.experts_workspace_bytes(1, layer["D"], layer["intermediate"], layer["topk"], layer["E"],
                                                layer["act"], False, flags, 0, 0, 0)
            ws = torch.empty(nb, dtype=torch.uint8, device="cuda")
            out = torch.empty_like(x)
            got = ops.experts_variant(x, ids, w, layer["table"], layer["sign_in"], layer["rot_in"],
                                      layer["intermediate"], layer["act"], layer["gate_limit"], layer["up_limit"],
                                      False, flags, 0, 0, 0, out, ws)
            torch.cuda.synchronize()
            assert torch.equal(ref, got), f"variant flags={flags} not bit-exact"
        print("DS M=1 bit-exact variants OK")
    else:
        print("CUDA not visible: skipping GPU self-check")
    print("SELF-TEST OK")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin-src", default="", help="plugin source dir (default: repo root)")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--layers", default="5,9,45")
    ap.add_argument("--presets", default="ds")
    ap.add_argument("--skip-flash", action="store_true")
    ap.add_argument("--skip-ds", action="store_true")
    ap.add_argument("--ms", default=DEFAULT_MS)
    ap.add_argument("--variants", default="reuse,alloc_out,route_fuse,small_tile,small_lb4,adaptive_relu2,combined",
                    help="comma-separated named presets from VARIANT_PRESETS")
    ap.add_argument("--specs", default="", help="extra variants: name=flags,act_warps,slice_target,rows_override;...")
    ap.add_argument("--spec-ms", default="", help="if set, only run --specs variants at these Ms (not yet filtered: reserved)")
    ap.add_argument("--graph-max-m", type=int, default=2048)
    ap.add_argument("--graph-reps", type=int, default=50, help="graph replays per timing sample (decode M<=48)")
    ap.add_argument("--graph-reps-prefill", type=int, default=5, help="graph replays per timing sample (M>=512)")
    ap.add_argument("--reps-decode", type=int, default=5)
    ap.add_argument("--reps-prefill", type=int, default=3)
    ap.add_argument("--inner-decode", type=int, default=20)
    ap.add_argument("--inner-prefill", type=int, default=1)
    ap.add_argument("--inner-host-decode", type=int, default=10)
    ap.add_argument("--inner-host-prefill", type=int, default=1)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-ms", default="1,4,6,16,48,512,1024,2048")
    ap.add_argument("--profile-variants", default="raw")
    ap.add_argument("--profile-reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "moe_result.json"))
    ap.add_argument("--dump-ref", default="", help="write baseline op outputs for --dump-ref-ms to this .pt file (no variants)")
    ap.add_argument("--dump-ref-ms", default="1,4,6,512")
    ap.add_argument("--old-ref", default="", help="compare baseline op outputs against a .pt file from --dump-ref")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        self_test(args)
        return 0
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run on one leased GPU card or use --self-test")
    args.ms_parsed = parse_csv_ints(args.ms)
    args.profile_ms_parsed = set(parse_csv_ints(args.profile_ms)) if args.profile_ms else set()
    args.profile_variants_parsed = parse_csv_strs(args.profile_variants)
    variants: Dict[str, Tuple[int, int, int, int]] = {}
    for name in parse_csv_strs(args.variants):
        if name not in VARIANT_PRESETS:
            raise SystemExit(f"unknown variant preset {name!r}; choose from {list(VARIANT_PRESETS)}")
        variants[name] = VARIANT_PRESETS[name]
    variants.update(parse_specs(args.specs))
    ops = pquant.ops()
    so_path = Path(pquant.__file__).with_name("_fitqk.so")
    meta = {
        "started_utc": utc_now(),
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_props": {"sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
                      "total_memory": int(torch.cuda.get_device_properties(0).total_memory)},
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0],
        "plugin_quant_py": pquant.__file__,
        "plugin_so": str(so_path), "plugin_so_sha256": sha256_file(str(so_path)) if so_path.is_file() else None,
        "script_sha256": sha256_file(__file__),
        "model_dir": args.model_dir, "manifest": args.manifest,
        "variants": {k: list(v) for k, v in variants.items()},
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool)) or v is None},
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "TRITON_CACHE_DIR",
                                               "FITQK_FEW", "TORCH_EXTENSIONS_DIR")},
        "command": sys.argv,
    }
    results: Dict[str, Any] = {"flash": {}, "preset": {}}
    dump_ms = parse_csv_ints(args.dump_ref_ms)
    collected_refs: Dict[str, torch.Tensor] = {}
    plugin_file = FitqFile(args.model_dir) if (not args.skip_flash) else None
    try:
        if not args.skip_flash:
            manifest = json.loads(Path(args.manifest).read_text())
            for layer_key in parse_csv_strs(args.layers):
                max_I = max(int(e["I"]) for e in manifest["layers"][layer_key]["experts"])
                t0 = time.time()
                layer = load_plugin_flash_layer(layer_key, max_I, plugin_file)
                t1 = time.time()
                print(f"[flash] loaded layer {layer_key} in {t1-t0:.2f}s pool={layer['pool_bytes']/1e6:.1f}MB "
                      f"I={layer['intermediate']}", flush=True)
                if args.dump_ref:
                    if layer_key in parse_csv_strs(args.layers) and parse_csv_strs(args.layers):
                        pass
                    collected_refs.update(collect_refs(layer, args, ops, dump_ms))
                else:
                    results["flash"][f"L{layer_key}"] = bench_layer(layer, args, ops, variants)
                del layer
                gc.collect()
                torch.cuda.empty_cache()
        if not args.skip_ds:
            for preset in parse_csv_strs(args.presets):
                layer = build_ds_preset(preset, "cuda", args.seed + 7001)
                if args.dump_ref:
                    collected_refs.update(collect_refs(layer, args, ops, dump_ms))
                else:
                    results["preset"][preset] = bench_layer(layer, args, ops, variants)
                del layer
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        meta["finished_utc"] = utc_now()
        if args.dump_ref:
            torch.save(collected_refs, args.dump_ref)
            print(f"wrote refs {args.dump_ref} keys={sorted(collected_refs)}")
        payload = {"meta": meta, "results": results}
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"wrote {out_path}")
        if plugin_file is not None:
            try:
                for mapper in getattr(plugin_file, "_maps", []):
                    mapper.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
