# Testing

The tests are split into fast CPU checks and separate GPU checks. CPU unit
tests use synthetic files and never need a GPU, network, or model checkpoint.

## CPU unit tests (L1)

Run from the repository root with the same Python environment that has vLLM
and the plugin's `_fitqk.so` built (only the extension-dependent checks need
the extension):

    python tests/run_cpu_tests.py -v

The tests cover:

- `test_tp.py` — TP=2/4 shard bounds, fused output and row-parallel partial
  sums, rotation/sign alignment, packed FITQ 1.0/2.0 and split gate/up reads,
  exact matrices, unsupported boundaries and a real FITQ 1.0 container.
  Packed checks independently reverse the kernel tile layout and compare
  numeric matrices with the full decoder rather than comparing packer output
  with itself.
- `test_tp_methods.py` — dense and MoE methods at TP=1/2/4, repeated fused
  matrices, uneven ReLU² experts, gated SiLU/GELU partial sums, per-expert
  128-alignment invariants, mixed gate/up rotation boundaries and unsupported
  parallel modes. Numeric checks read weights, scales and signs back through
  the actual expert-table pointers.
- `test_engram.py` — `int8row` Engram table offsets/scales, local row ranges,
  placement resolution, aggregate row-cache sharing, DeepSeek 24 GiB default
  and generic 14 GiB default, prefetch resolution, decode formula, fixed
  staging buffers, `stats()`/`counters()` and per-lookup counter JSONL logging.
- `test_engram_lookahead.py` — default-off lookahead env gates, CPU n-gram
  hash twin vs scalar reference, page-range coalescing and warmers, request
  window/prefix/abort/preempt/rewind/stale paths, chain ordering, L1 scale
  warm records and host hook fail-closed contracts.
- `test_engram_kernel_host.py` — compiles `tests/engram_store_test.cpp` with a
  normal C++20 compiler (no ATen/CUDA) and checks the exact
  `kernels/engram_store.h` LRU cache, resident scales, batch dedupe/direct
  fallback, parallel pread correctness and host stats; skips if no compiler.
- `test_deepseek.py` — loader role/table/PP-stage filtering, DeepSeek header
  metadata, TP head ranges, local-only lookup, last-rank padding, direct-forward
  gathering, global DEAD_ID/out-of-range ownership masking and Q6_K fallback
  guards.
- `test_vision.py` — DeepSeek-V4.1 vision/aligner TP shard plans (QKV,
  merged gate/up, column, row, replicated; bias rules), local int8row/exact
  loading versus full-record decode, `image_*` BF16→F32 cast, PP1/text-only
  skip without plain reads, non-DS fallback path and BF16/`image_start` dtype
  contracts.
- `test_dspark.py` — separate-draft DSpark quantization and load-format shim.
- `test_fitq_draft.py` — separate FITQ 1.0 DSpark draft mapping, loader and TP
  guards: `mtp.*` / `main_proj` / shared / `fused_wqa_wkv` name mapping,
  draft-only vs in-checkpoint classification from file records, `wo_a`
  unpacking, and TP2 loading when the current vllm config is still the
  target's (draft weight loading runs outside `set_current_vllm_config`).
- `test_tp_guards.py` — active vision/aligner (including dev909 zero-count
  options and MM embeddings), DSpark relay/context-WKV/sampling, draft
  TP/PP/loader, native separate-draft, in-checkpoint/unpacked FITQ draft and
  Q6_K TP guards. DSpark PP checks cover relay-free target partitions (for
  DeepSeek-V4.1 the default `20,20`), relay-crossing partitions, invalid
  partitions and the last-stage aux-layer boundary, including active-vision
  DS TP2 on `20,20` (and rejection when relay-crossing/data mode). This
  includes wrapper ordering and the dev909 draft-TP fallback before
  `draft_parallel_config` is created. It also checks that the DeepSeek
  decoder-replay guard disables replay when a stage starts at or after the
  last KV-source cut.
- `test_embedding.py` — on-card `int8row` embedding method (TP1/TP2 local row
  slices, uint8+fp16 parameters, exact row decode vs `FitqFile.plain`, loader
  integration, byte accounting; optional real-file checks gated on
  `FITQ_TEST_MODEL_DIR`).
- `test_ds_kv.py` — DeepSeek-V4.1 SM80 KV dtype selection, the plain BF16
  sparse-MLA fallback formula and shim installation, including fail-loud
  Ampere import/interface-drift checks, effective-patch verification, the
  1024-byte BF16 pipeline-copy route and the NVFP4 rejection path.
- `test_fitq1_dynamic.py` — FITQ 1.0 dynamic activation-scale analysis,
  including TP row-local scales and integer bounds.
- `test_perf_fixes.py` — dense large-batch shape selection gates/fallback
  (short-K, narrow-N, fused matrices, SM-count wave effect) and eager linear
  dispatch: raw `_fitqk.linear` bypass, custom-op fallback under
  compile/tracing/fake/CUDA-graph capture, `MAX_ROWS` splitting, zero-row
  shortcut and order/unquantized-matrix numeric output with a CPU stand-in op.
- `test_experts_proto.py` — MoE prototype helpers (caller-owned output and
  workspace, flag decoding).
- `test_moe_small_m.py` — default-off exact MoE small-M arm: gate parsing,
  M=9..15 and blocks shape guard, flags=19 forwarding and workspace call.
- `test_moe_pool_memory.py` — MoE pool sign dedupe/drop layout.
- `test_ptxas_gate.py` — ptxas log parser, strict criteria, report-only
  default, and the build's live-output runner.
- `test_dev909_integration.py` — the real vLLM layers, loaders and config
  classes behind the DeepSeek-V4.1, DSpark, vision and embedding paths on
  CPU, with the TP rank and world size mocked to one rank. Checked against
  vLLM `0.36.0rc1.dev909`.

Optional checks against a real FITQ folder (one gated test each in
`test_deepseek.py` and `test_engram.py`):

    FITQ_TEST_MODEL_DIR=/path/to/model python tests/run_cpu_tests.py -v

`CUDA_VISIBLE_DEVICES=""` is set by the runner so the tests do not touch GPUs.
Set `VLLM_DEV909_SRC=/path/to/vllm-dev909` to include the real dev909
`duplicate_context_wkv_weights()` shard-ID/shared-storage contract check;
without it, that check skips. Import stubs used for CPU tests are not a real
dev909 runtime. The real-vLLM integration checks also compare the plugin's
relay-free PP layout calculation with dev909's `get_pipeline_boundaries` and
assert the native DSpark context-WKV projection is replicated
(`disable_tp=True`) with local-logits/sharded-sampling hooks present, and
exercise the plugin's decoder-replay stage-cut guard against the real
dev909 `DeepseekV4Model` policy. The same real-dev909 runner also runs
`test_ds_kv.py` against the real DeepSeek-V4.1 Ampere modules and real
vision TP tests against actual `QKVParallelLinear`/`MergedColumnParallelLinear`/
`ColumnParallelLinear`/`RowParallelLinear`/`ReplicatedLinear` modules
(`TestRealDev909VisionTP`).

## Build check (L2)

With a CUDA toolkit matching the installed PyTorch build:

    CUDA_HOME=/path/to/cuda python kernels/build.py

The build always passes `-Xptxas=-v` and records the parsed register/spill
report to `ptxas_report.json` in the plugin root (override with
`FITQK_PTXAS_OUT`). It is **report-only by default**: findings against the
strict criteria (`verify_ptxas.DEFAULT_LIMITS`: 0 spill bytes,
`multiply_experts` <= 128 registers, required
`multiply_experts`/`activate`/`route` families) are printed and preserved in
the JSON `failures`/`pass` fields, but they do not fail the build. The
default policy is not a claim that every kernel is spill-free; real merged
builds currently have pre-existing spill findings.

Opt in to the strict gate with `FITQK_PTXAS_GATE=1` (or run
`python kernels/verify_ptxas.py LOG --strict`); it exits non-zero on findings.
Use `FITQK_PTXAS_LIMITS=/path/to/limits.json` or `--limits` to evaluate a
documented baseline or custom criteria. Without `FITQK_PTXAS_GATE=1` (or with
`=0`) the build stays report-only.

This produces `vllm_fitq/_fitqk.so`. Verify the extension loads and exposes the
expected operations for the current PyTorch/CUDA ABI:

    python -c "from vllm_fitq.quant import ops; print([n for n in dir(ops()) if not n.startswith('_')])"

Record the extension SHA-256 and the torch/CUDA/Python versions with each
validated install.

## GPU checks (L3)

For DeepSeek-V4.1 vision, follow the dedicated plan in
[`gpu-ds-vision-validation.md`](gpu-ds-vision-validation.md): PP4/TP1
functional gate first (image prompt/API/DSpark/memory), then TP2×PP2
(parity, memory/KV sweep, encoder cache, DSpark acceptance). Do not run it
while a production Mooncake service is using the cards; use a separate
validation port and runtime.

GPU tests are separate scripts because they need cards and real weights.
For the Engram row-cache/fetch/prefetch changes, the arm matrix, probes,
memory gates and counter checks are in
[engram-prefill.md](engram-prefill.md).
For the dense dispatch/performance changes, validate in this order: rebuild
`_fitqk.so` with `kernels/build.py`, run `tests/test_math.py MODEL` for real
weight numeric parity across all row counts, then run the dense shape/dispatch
microbench on one free GPU card:

    python tests/bench_linear_shapes.py --rows 512,1024,3328,4032

The microbench prints raw `_fitqk.linear` (eager `FitqLinearMethod.apply`
path) versus public `fitq_linear` times per N x K and checks their outputs
are identical; it includes short-K and narrow-N shapes. Keep the existing
MoE `tests/test_moe.py` parity check in the same validation pass. The
general tests are:

1. Extension and operator parity: compare `linear`, `experts` (both SiLU clamp
   and variable-width ReLU²), `engram` lookup, and the V4 compressed-record
   writer against PyTorch or reference implementations on synthetic/reduced
   shapes, including CUDA graph capture and replay.
2. Model parity and performance: run the real FITQ checkpoint on the target
   parallel layout, check layer/whole-model numeric parity, then run
   same-session A/B comparisons with clock and power limits fixed and record
   the limits alongside results.
3. Integration: PP stage loading, separate DSpark draft loading, Engram
   SSD/host-RAM row cache modes and KV cache mode checks.
4. TP=2 and TP=4, alone and with PP=2: compare each dense row/column shard and
   MoE partial sum with TP=1, including uneven experts and both gate
   rotations. Check output-head gathering, shared experts, final all-reduce
   placement and CUDA-graph replay. FITQ 1.0 uses a dynamic activation scale
   per local row, so TP is not expected to be bit-identical to TP=1; record the
   numerical difference instead of assuming tile equality is sufficient.
   DeepSeek Engram TP row slices and gathering, DSpark and draft
   layouts still require real dev909 kernel execution and
   multi-rank GPU tests. A relay-free DeepSeek TP2xPP2 layout (e.g. `20,20`)
   passes the CPU DSpark contract, but multi-rank context-WKV/sampling and
   draft-target TP coupling, relay-crossing PP partitions with TP, active
   vision GPU execution, numerical parity, serving memory and performance
   remain unvalidated. CPU contract guards and vision slice/loader tests do
   not replace them; see `gpu-ds-vision-validation.md`.

The existing GPU scripts under `tests/` (`test_math.py`, `test_moe.py`,
`test_unpack.py`, `test_model.py`, `test_decode.py`) remain available for real
FITQ files and FITQ 2.0 folders.
