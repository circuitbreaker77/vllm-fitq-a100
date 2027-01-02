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
- `test_embedding.py` — on-card `int8row` embedding method (TP1/TP2 local row
  slices, uint8+fp16 parameters, exact row decode vs `FitqFile.plain`, loader
  integration, byte accounting).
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
- `test_dev909_integration.py` — the real vLLM `ReplicatedLinear`,
  `VocabParallelEmbedding`, `AutoWeightsLoader` and the FITQ loader on CPU,
  with the TP rank and world size mocked to one rank. Checked against vLLM
  `0.36.0rc1.dev909`.

`CUDA_VISIBLE_DEVICES=""` is set by the runner so the tests do not touch GPUs.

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

GPU tests are separate scripts because they need cards and real weights.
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
3. Integration: PP stage loading and KV cache mode checks.
4. TP=2 and TP=4, alone and with PP=2: compare each dense row/column shard and
   MoE partial sum with TP=1, including uneven experts and both gate
   rotations. Check output-head gathering, shared experts, final all-reduce
   placement and CUDA-graph replay. FITQ 1.0 uses a dynamic activation scale
   per local row, so TP is not expected to be bit-identical to TP=1; record the
   numerical difference instead of assuming tile equality is sufficient.
   Model-specific adapters remain separate validation items until their TP
   follow-ups land.

The existing GPU scripts under `tests/` (`test_math.py`, `test_moe.py`,
`test_unpack.py`, `test_model.py`, `test_decode.py`) remain available for real
FITQ files and FITQ 2.0 folders.
