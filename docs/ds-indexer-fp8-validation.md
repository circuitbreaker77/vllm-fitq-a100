# DeepSeek-V4.1 indexer: default-off production gates

This page documents the default-off SM80 DeepSeek-V4.1 indexer K-reuse and
584-byte V4 codec unpack gates and the GPU validation script. Both gates are
**default-off** and the production default path is unchanged.

## What changed

| File | Change |
|---|---|
| `vllm_fitq/ds_v4_unpack.py` | New: patches upstream `ampere/sparse_mla.py` globals (`ue8m0_bf16x2`, `e4m3x2_bf16`) with high-byte PRMT placement + combined single-FMA scale; tags scale codes >=135 and uses the original two-FMA fallback. |
| `vllm_fitq/ds_indexer.py` | New: production Triton MXFP4 indexer. Ragged prefill uses G=8 query rows/CTA with K reuse and dynamic `tl.range(num_stages=2)`; mixed `row_starts` groups fall back per row inside the CTA. Paged decode uses G=1 with the same dynamic loop. Wraps upstream `mqa_logits`/`paged_mqa_logits` and falls back for unsupported shapes, FP8 compact rows and decode `group != 1`. |
| `vllm_fitq/ds_kv.py` | Calls `install_ds_v4_unpack()` after the DS KV shim installs (no-op unless the env gate is on). |
| `vllm_fitq/deepseek41.py` | Calls `install_ds_indexer_shim()` during table setup (no-op unless the env gate is on). |
| `tests/test_ds_indexer_fp8_prod.py` | CPU contract/numeric tests (see below). |
| `tests/gpu_validate_ds_indexer_fp8_prod.py` | One-card GPU validation gates and timing measurements. |

## Environment gates (default off)

| Variable | Default | Effect |
|---|---|---|
| `VLLM_FITQ_DS_INDEXER_KREUSE` | `0` | Installs the DS indexer wrappers: prefill G=8 K-reuse + dynamic `num_stages=2`; decode G=1 dynamic. Unsupported shapes call upstream. |
| `VLLM_FITQ_DS_V4_UNPACK` | `0` | Installs the DS 584-byte V4 CuTe unpack patch (high-byte PRMT + single combined FMA, two-FMA fallback for scale code >=135). |

Unknown/false values leave the gates off. When a gate is on and the upstream
interface is missing or changed, installation fails loud (no silent no-op) and
rolls back.

## Precision policy caveat (no decision made)

1. **DS indexer logits (G=8 prefill vs G=1 upstream).** The arithmetic is the
   same MXFP4 decode + BF16 MMA + weighted ReLU head sum in FP32; the MMA and
   reduction layout at `N_COLS > 32` changes only the **FP32 accumulation
   order**. On the microbench DS shapes the logits differ by `max_abs <= 9.8e-4`
   (observed range `1.2e-4 .. 9.8e-4`), and the top-512 overlap is **1.0 at
   every sampled row and shape**. The validation gate uses `max_abs <= 2e-3`
   and requires top-k overlap 1.0; logits are **not bitwise**. The in-kernel
   mixed-`row_starts` fallback is gated the same way.
2. **DS 584-byte V4 CuTe unpack.** High-byte PRMT placement is bit-identical to
   the old placement for all 256 E4M3 codes. The combined single-FMA scale is
   bit-exact for scale codes 0..134; scale codes 135..255 overflow the combined
   BF16 factor and take the original two-FMA fallback, so the patched codec is
   bit-exact for all 256 codes x all 256 scale codes (CPU proof in
   `tests/test_ds_indexer_fp8_prod.py`). No precision change.

## CPU tests (no GPU)

Full CPU suite:

    python tests/run_cpu_tests.py

Targeted:

    python -m unittest -v test_ds_indexer_fp8_prod

Coverage: DS V4 placement/single-FMA exactness scale 0..134 and >=135 fallback;
V4 install/rollback/fail-loud; indexer gate/dispatch/fallback (prefill G=8,
decode G=1, mixed starts, unsupported heads, FP8 compact, decode `group=2`);
MXFP4 decode values; ragged/paged CPU references; top-k-overlap and
FP32-order parity gate accept/reject cases.

On a host with real vLLM and Triton, use the same test through
`python tests/run_cpu_tests.py -v` (the optional real-dev909 checks run when
`VLLM_DEV909_SRC` is set). Triton kernels are not compiled on a CPU-only
machine; the GPU script below exercises them.

## GPU validation gates and exact commands

One SM80 card (A100 or CMP 170HX), 175 W power limit, SM clock pinned
1410 MHz, fresh Triton cache:

    sudo -n nvidia-smi -pl 175
    sudo -n nvidia-smi -lgc 1410,1410
    CUDA_VISIBLE_DEVICES=0 python tests/gpu_validate_ds_indexer_fp8_prod.py \
      --out validation.json
    sudo -n nvidia-smi -rgc

Fast smoke:

    CUDA_VISIBLE_DEVICES=0 python tests/gpu_validate_ds_indexer_fp8_prod.py \
      --quick --out validation-quick.json

`--skip-timing` runs the functional gates only; `--speed-report-only` records
raw speedups without failing pass on speed thresholds. The default runs
CUDA-graph timing as well and records power/clock snapshots from `nvidia-smi`.

**Required gates (script exits 0 and JSON `"pass": true` only if all pass):**

1. **Default-off:** with no `VLLM_FITQ_*` gate set, `ds_indexer` and
   `ds_v4_unpack` both report false.
2. **DS indexer (MXFP4, H=32, top-512):**
   - prefill G=8 vs upstream CuTe G=1 at ctx 4096/34000/169000/250000 x
     rows 512/2048: `topk_overlap.min == 1.0` and `max_abs <= 2e-3`
     (FP32-order tolerance; microbench observed <= 9.8e-4) on every shape;
   - mixed-`row_starts` groups (boundary inside an 8-row group) pass the same
     gate;
   - paged decode G=1 vs upstream paged CuTe at ctx 4096/250000 x rows 1/6
     passes the same gate;
   - timing gate: prefill speedup >=1.3x vs upstream CuTe at ctx >= 34K
     (production-CuTe anchor; the microbench measured 1.84-2.05x vs the G=1
     static Triton prototype).
3. **DS 584-byte V4 CuTe unpack:** patched codec bit-exact (integer-bit
   compare) vs upstream for H16/H32 x seq 443/1664/4096 + decode 1/6, and for
   scale-code-135/200 fallback caches.

**Later, before any default flip (not run here):** full-boot DeepSeek-V4.1
prefill A/B (8 indexer sources, prefill gate >=3% end-to-end) and the
precision-policy call. The production default stays unchanged.
