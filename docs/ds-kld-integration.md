# DeepSeek-V4.1 integration notes

This page records the default-off DeepSeek-V4.1 gates, the exact MoE small-M
arm, the dense-t4 blocker and the extension rebuild requirement.

## Default-off gates

- `VLLM_FITQ_DS_INDEXER_KREUSE=1` installs the SM80 Triton MXFP4 indexer
  (prefill G=8 K-reuse, decode G=1 dynamic; unsupported shapes call upstream).
- `VLLM_FITQ_DS_V4_UNPACK=1` installs the 584-byte V4 CuTe unpack patch
  (high-byte PRMT + single combined FMA; two-FMA fallback for scale code >=135).

Both stay off by default; setting a gate on when the upstream interface is
missing or changed fails loud and rolls back. See
[ds-indexer-fp8-validation.md](ds-indexer-fp8-validation.md) for the precision
caveats and GPU validation gates.

## Exact MoE small-M arm (default off)

`VLLM_FITQ_MOE_SMALL_M=1` (default 0; FITQ 1.0 only; `blocks=True` stays on
the baseline path) routes `FitqMoE.apply` through the exact flags-19 path:
route+convert fusion, 8/16-row small tile with `__launch_bounds__(256, 4)`,
caller workspace/out reuse. Shape guard: eligible only for tokens `<= 8` or
`>= 16`; 9..15 fall back to the baseline because the synthetic shared-routing
M=12 shape measured -8.39 % per-layer graph while uniform M=12 and M=1/6/16+
were non-regressing. A one-line marker is logged through `vllm.fitq` on the
first eligible call.

Model boot/parity gate (TP2xPP2 20,20, util 0.98, mat 2048, 1M, FP8 KV,
vision, Engram G14, DSpark separate FITQ draft, graphs on): boot PASS 48/48
with marker in 4 workers, KV 5,191,157 tokens / 4.95x @1M, 9 FULL / 19
PIECEWISE captures, 0 errors/tracebacks/OOM; parity 32/32 token IDs match the
baseline; decode probe 512->256 tokens OK, decode-only median step 27.12 ms;
memory gate PASS (min MemAvailable 60.94 GiB). Default remains off.

## Dense t4 blocker

The dense t4 candidate has no production model path: cached grouped-wo_a
microbench helpers alone do not make an arm runnable. A real arm needs the
M-gated BF16 dequant path (prefill only, never decode; M>=2048) plus
extension rebuild, parity and masked-KLD gates. Until then `GATE=dense_t4`
remains fail-closed BLOCKED.

## Extension rebuild gate

Engram C++ changes and the small-M kernels mean an older `_fitqk.so` must not
be used for GPU validation. Rebuild `_fitqk.so` in an isolated CUDA 13/sm_80
runtime, record its sha256, verify the op namespace (including `engram_stats`
and the `experts_variant` helpers), run extension boundary/CPU tests and one
spot boot on the clean DS host before any masked-KLD arm.
