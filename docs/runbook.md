# Install, build and switch runbook

## Supported environment

- NVIDIA A100 / compute capability 8.0 (SM80). Other architectures keep
  upstream behavior for DeepSeek-V4.1 KV and are not tested by this fork.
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

DeepSeek-V4.1-Flash-1214 FITQ 1.0 (`model.fitq` folder), FP8 V4 KV, separate
DSpark draft:

    vllm serve MODEL_DIR \
      --quantization fitq --load-format fitq \
      --kv-cache-dtype fp8 \
      --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
      --tool-call-parser deepseek_v41 \
      --speculative-config '{"method": "dspark", "model": "/path/to/dspark_dir", "num_speculative_tokens": 5, "draft_load_config": {"load_format": "safetensors"}}'

The target loader skips in-file `role: mtp` records without error. Engram
tables come from the file's `int8row` records; see
[`running.md`](running.md#deepseek-v41-flash-on-several-cards) for
`VLLM_ENGRAM_PLACEMENT=auto|ssd|ram`, `VLLM_ENGRAM_ROW_CACHE_GIB`,
`VLLM_ENGRAM_PREFETCH`, the cache/fetch knobs and counter logging in
[`engram-prefill.md`](engram-prefill.md), and the optional `FITQ_ENGRAM_TABLE`
fallback.

DeepSeek-V4.1 vision (image input) needs no extra flag beyond removing
`--language-model-only`; keep `--mm-encoder-tp-mode weights` for TP>1 and use
the Python frontend. The first PP stage builds the tower and loads its
`int8row`/`exact` records as local TP slices; later stages/text-only skip
them. Add `--limit-mm-per-prompt '{"image": 4}'` (or 1) and optionally
`--encoder-cache-size 1024` when memory-profiling the encoder. Image requests
use chat `image_url`; TP2×PP2 relay-free `20,20` also needs the DSpark
active-vision contract. Validate with the PP4/TP1 then TP2×PP2 plan in
[`gpu-ds-vision-validation.md`](gpu-ds-vision-validation.md) (client probe:
`tests/gpu_vision_battery.py`); do not run it while a production Mooncake
service is using the cards.

## Switch checklist

1. Build the extension with the production vLLM environment and run
   `python tests/run_cpu_tests.py -v`; confirm zero failures (read-only local
   metadata checks may be enabled for the target checkpoints).
2. Run the L3 GPU checks described in [`testing.md`](testing.md): operator
   parity (including CUDA graph replay), model parity, PP/draft/Engram/KV
   integration and clock/power-pinned A/B against the current stack. For
   DeepSeek-V4.1 vision, run the dedicated
   [`gpu-ds-vision-validation.md`](gpu-ds-vision-validation.md) gate (PP4/TP1
   functional first, then TP2×PP2) before enabling image serving.
3. Record the plugin commit, `_fitqk.so` SHA-256, vLLM pin, torch/CUDA/Python
   versions, serve flags and test results in the deployment manifest.
4. Keep the existing stack available for rollback; switch by stopping one
   serving process and starting the other. Do not run two models on the same
   cards.
5. On a fresh host or environment, repeat the build and CPU tests before
   serving.
