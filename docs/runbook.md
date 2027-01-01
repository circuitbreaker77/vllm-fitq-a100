# Install, build and switch runbook

## Supported environment

- NVIDIA A100 / compute capability 8.0 (SM80). Other architectures keep
  upstream behavior and are not tested by this fork.
- Unmodified upstream vLLM. The plugin registers through
  `vllm.general_plugins` (`fitq = "vllm_fitq:register"`) and uses public hooks:
  quantization config registration/override precedence, model loader,
  config parser and model registry. Compatibility was CPU-checked against
  vLLM `0.36.0rc1.dev909` (commit `27ea8d36`); upstream development used
  `0.36.0rc1.dev870`.
- PyTorch 2.14 with CUDA 13.x (the plugin builds its extension with the CUDA
  toolkit matching PyTorch), Python 3.10+.

## Build and install

1. Build the CUDA extension in the selected vLLM environment:

       CUDA_HOME=/path/to/cuda python kernels/build.py

   The build records `ptxas_report.json` (registers/spills per kernel) and is
   report-only by default. Set `FITQK_PTXAS_GATE=1` only when the strict gate
   is wanted; pre-existing kernel spill findings are kept raw in the report.

2. Install the plugin without changing vLLM or its dependencies:

       pip install --no-deps -e .

   The `vllm.general_plugins` entry point makes `vllm_fitq:register` load in
   API, engine and worker processes. Rebuild `_fitqk.so` after changing the
   CUDA toolkit or PyTorch.

3. Run the CPU tests:

       python tests/run_cpu_tests.py -v

## Serving a model

    vllm serve MODEL_DIR \
      --quantization fitq --load-format fitq --dtype bfloat16

`--tensor-parallel-size 2` or `4` and `--pipeline-parallel-size` can be
combined subject to the FITQ alignment and model-adapter limits in
[`kernel-parity.md`](kernel-parity.md#tensor-parallelism). See
[`running.md`](running.md) for per-model options.

## Switch checklist

1. Build the extension with the production vLLM environment and run
   `python tests/run_cpu_tests.py -v`; confirm zero failures (read-only local
   metadata checks may be enabled for the target checkpoints).
2. Run the L3 GPU checks described in [`testing.md`](testing.md): operator
   parity (including CUDA graph replay), model parity, PP/TP integration and
   clock/power-pinned A/B against the current stack.
3. Record the plugin commit, `_fitqk.so` SHA-256, vLLM pin, torch/CUDA/Python
   versions, serve flags and test results in the deployment manifest.
4. Keep the existing stack available for rollback; switch by stopping one
   serving process and starting the other. Do not run two models on the same
   cards.
5. On a fresh host or environment, repeat the build and CPU tests before
   serving.
