# vllm-fitq-a100

Run [FITQ](https://github.com/Morrowmake/fitq)-quantized models on **unmodified vLLM**, with CUDA kernels tuned for the A100.

FITQ stores weights in 0.5 to 6 bits (or plain 8) in a form a GPU can unpack while multiplying. vLLM doesn't read it. This plugin adds it with two options, `--quantization fitq --load-format fitq`: no fork, no patches to install, and vLLM's own model code, drafting, tool calls and image input keep working.

Both versions of the format load: FITQ 1.0 (one `.fitq` file) and FITQ 2.0 (a folder of safetensors files with `fitq_manifest.json`). The plugin sees which one it is.

> **FITQ 2.0** is tested with the models below. Files that need features outside the specification are refused. All FITQ 1.0 models keep working.

*An independent project, not affiliated with Morrowmake or vLLM.*

## Supported models

Measured on A100 80GB PCIe cards, one request at a time, temperature 0, with the drafter named in [docs/running.md](docs/running.md). Speed with a drafter depends on how predictable the text is. Other models may work without changes: see [docs/adding-models.md](docs/adding-models.md).

### FITQ 2.0

| Model | Type | Bits per weight | Cards | Power limit | Drafter | Essay / code / JSON, tok/s | Reading a prompt, tok/s |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | experts | 1.75 | 1 | 175 W | MTP, in the file | 261 / 251 / 251 | 9,000 |
| Qwen4-35B-A3B | experts | 3.0 | 1 | 175 W | MTP, in the file | 210 / 270 / 263 | 9,000 |
| Qwen4-35B-A3B | experts | 3.75 | 1 | 175 W | MTP, in the file | 190 / 222 / 242 | 9,100 |
| Qwen4-35B-A3B | experts | 3.75 | 1 | 175 W | DFlash2, separate | 180 / 249 / 302 | 9,300 |
| Qwen4-35B-A3B | experts | 4.0, rest bf16 | 1 | 175 W | MTP, in the file | 165 / 177 / 201 | 9,700 |
| [Agent-Venus 125B-A6B](https://huggingface.co/circuitbreaker77/Agent-Venus-125BA6B-FITQ2-4.0bpw) | experts | 4.0 | 1 | 175 W | MTP, in the file | 161 / 203 / 196 | 3,600-4,100 |
| NemoChonk Nano 95B-A7B (Mistral 5) | experts | 3.15 | 1 | 175 W | MTP, in the file | 122 / 143 / 130 | 5,400 |
| Muse Glimmer 1.5 30B | dense | 6.0 | 1 | 175 W | DFlash2, separate | 71 / 90 / 105 | 2,150 |
| GLM-5.3-Flash | experts | 4.1 | 3 | 175 W | DFlash2, separate | 74 / 97 / 119 | 4,300 |
| NemoChonk Flash 422B-A24B (Mistral 5) | experts | 3.5 | 3 | 175 W | MTP, in the file | 65 / 75 / 69 | 3,700 |
| Hy4.1 Flash | experts | 4.0 | 4 | 175 W | DFly 2.1, in the file | 62 / 82 / 89 | 5,000 |
| Hy4.1 Flash | experts | 4.0 | 4 | 175 W | none | 48 / 48 / 48 | 6,400 |
| Hy4 Flash | experts | 4.0 | 4 | 175 W | DFly, in the file | 59 / 82 / 89 | 5,000 |
| Hy4 Flash | experts | 4.0 | 4 | 175 W | none | 48 / 48 / 48 | 6,600 |

Agent-Venus is a finetune of Qwen3.8-Flash-Next. Its n-gram table (52 GB) stays on the SSD, so the model fits on one card with a full 262K-token chat; the higher prompt speed is for text that was read before.

The 2.0 kernels are about as fast as the 1.0 ones: 95 against 97 steps per second on Qwen4. Two versions of Qwen4's built-in drafter are around: the one in the 1.0 and the 3-bit file guesses more tokens per step than the one in the other three. More in [docs/running.md](docs/running.md#fitq-20-files).

### FITQ 1.0

One FITQ file was tested per model.

| Model | Type | Bits per weight | Cards | Power limit | Essay / code / JSON, tok/s | Reading a prompt, tok/s |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | experts | 4.0 | 1 | 175 W | 209 / 270 / 301 | 8,400-9,000 |
| Gemma 4 26B-A4B | experts | 4.0 | 1 | 150 W | 199 / 331 / 349 | 6,800-7,000 |
| Inkling 2 Mini | experts | 4.7 | 1 | 175 W | 168 / 237 / 180 | 6,200-6,400 |
| Qwen3.8-Flash-Next | experts | 3.25 | 1 | 175 W | 138 / 136 / 188 | 3,900 |
| Gemma 4 12B | dense | about 6.5 | 1 | 150 W | 136 / 245 / 251 | 3,800-4,500 |
| NemoChonk Nano 95B-A7B (Mistral 5) | experts | 4.0 | 1 | 175 W | 116 / 156 / 139 | 5,900 |
| Qwen3.8 27B | dense | 4.0 | 1 | 175 W | 94 / 107 / 131 | 2,650 |
| Gemma 4 31B | dense | 4.0 | 1 | 150 W | 80 / 128 / 133 | 1,350 |
| GLM-5.3-Flash | experts | 3.5 | 2 | 175 W | 78 / 98 / 107 | 1,900-2,300 |
| Muse Glimmer 1.5 30B | dense | 3.8 | 1 | 175 W | 89 / 125 / 150 | 2,900 |
| DeepSeek-V4.1-Flash-1214 | experts | 3.0 | 4 | 175 W | 73 / 152 / 135 | 2,000 |
| NemoChonk Flash 422B-A24B (Mistral 5) | experts | 3.0 | 2 | 175 W | 68 / 75 / 73 | 3,400 |
| DeepSeek-V4.1-Flash-1214, no drafter | experts | 3.0 | 3 | 150 W | 56 / 56 / 56 | 2,500-3,700 |

Prompts have about 25,000 tokens (28,000-35,000 for the rows not at 175 W). Qwen3.8 27B and NemoChonk Flash use the current kernels. The other rows were measured before the [latest speed-up](#latest-speed-up-2026-12-25), those not at 175 W also before an earlier one. For DeepSeek and Flash-Next, whose n-gram tables stay on the SSD by default on smaller hosts, a prompt that was read before is faster: up to 3,800 and 4,300.

### Latest speed-up (2026-12-25)

| Model | Reading a prompt of 25,000 tokens, tok/s | Writing with a drafter |
|---|---|---|
| Hy4.1 Flash | 2,700 -> 5,000 (+83%) | +6-15% |
| Hy4 Flash, no drafter | 3,700 -> 6,600 (+79%) | 45 -> 48 tok/s without one |
| GLM-5.3-Flash, 2.0 | 3,020 -> 4,320 (+43%) | about +3% |
| Qwen3.8 27B, 1.0 | 2,490 -> 2,650 (+6%) | unchanged |
| Qwen4-35B-A3B, 2.0, 3.75 bits | 8,750 -> 9,150 (+5%) | unchanged |

Most of it comes from a new kernel for sparse attention and faster token selection (Hy4.1, GLM) and from kernels for large batches that need fewer instructions (all models). Hy4.1 and GLM also have 9% and 4% more room for context. Details: [docs/kernel-findings.md](docs/kernel-findings.md#speed-round-of-2026-12-25).

## Requirements

- NVIDIA A100. The kernels are built for compute capability 8.0 and were only tested on the 80GB PCIe card.
- Linux, and a vLLM version with your model. Developed on the nightly `0.36.0rc1.dev870+gfbad252b9` with PyTorch 2.14 and CUDA 13.2; CPU import, registration and configuration checks also cover `0.36.0rc1.dev909` (commit `27ea8d36`). Parts of the plugin hook into vLLM internals, so other versions may need changes. Hy4.1 Flash needs a nightly of 2026-12-24 or later.
- To build: `nvcc` of PyTorch's CUDA version and a C++ compiler it accepts (we use GCC 11).

## Install

In the Python environment that has vLLM:

    git clone https://github.com/circuitbreaker77/vllm-fitq-a100
    cd vllm-fitq-a100
    CUDA_HOME=/path/to/cuda python kernels/build.py
    pip install --no-deps -e .

The build writes a ptxas register/spill report to `ptxas_report.json`
(`FITQK_PTXAS_OUT` overrides the path) and is report-only by default; set
`FITQK_PTXAS_GATE=1` to opt in to the strict gate (see
[docs/testing.md](docs/testing.md#build-check-l2)).

vLLM finds the plugin by itself. Build again after changing PyTorch or CUDA.

## Use

    vllm serve MODEL_DIR --quantization fitq --load-format fitq --dtype bfloat16

`MODEL_DIR` is the model's folder as published: one `.fitq` file (FITQ 1.0), or `fitq_manifest.json` with its safetensors files (FITQ 2.0), plus the model's config and tokenizer files. Add the drafter and parser options for your model from [docs/running.md](docs/running.md); the drafter makes most models about twice as fast.

Small published weight changes and LoRA adapters can be applied to any FITQ model at start, without changing its files: `export FITQ_EDIT=FILE_OR_FOLDER`, see [docs/running.md](docs/running.md#weight-edits-and-lora-adapters).

On A100 (SM80), DeepSeek-V4.1 FITQ attention uses the 584-byte V4 FP8 MLA KV layout for both caches (`--kv-cache-dtype auto`, `fp8`, or `fp8_ds_mla`) and rejects FP4/NVFP4 KV; `--kv-cache-dtype bfloat16` selects plain BF16 rows. A separate DSpark draft directory keeps its own quantization config and safetensors loader. With TP=2, a DeepSeek-V4.1 PP=2 split that starts the last stage at layer 20 (`VLLM_PP_LAYER_PARTITION=20,20`) needs no cross-stage cache relay; that layout passes the CPU DSpark contract guards, pending multi-rank GPU validation. Both adjustments are plugin shims on unmodified vLLM.

DeepSeek-V4.1 n-gram (Engram) tables stored as `int8row` in `model.fitq` are read directly, including TP=1/2/4 local head ranges. By default (`VLLM_ENGRAM_PLACEMENT=auto`) the aggregate table is loaded into host RAM when it fits in available memory and otherwise stays on disk with a bounded host-RAM row cache. `VLLM_ENGRAM_ROW_CACHE_GIB` is an aggregate per-table budget across TP ranks (DeepSeek-V4.1 default 24 GiB/layer when unset; generic default 14 GiB; set 0 to disable), allocated pro-rata by local rows with integer flooring. The SSD row cache is 8-way set-associative LRU with resident scales, within-batch dedupe and 8 parallel host readers (`VLLM_ENGRAM_FETCH_THREADS`), and uses vLLM's prefetch side stream on CUDA unless `VLLM_ENGRAM_PREFETCH=0`. `VLLM_ENGRAM_COUNTER_LOG=<path>` writes per-lookup counters/timing JSONL; see [docs/engram-prefill.md](docs/engram-prefill.md). Use `ssd` or `ram` to choose explicitly; RAM placement reads only each rank's local row slice. 4-bit `packedrow` tables are not supported. The older external `FITQ_ENGRAM_TABLE` GGUF Q6_K fallback remains TP=1-only.

## Accuracy

### FITQ 2.0

Checked with Qwen4-35B-A3B at 3.75 bits: about 0.6% error per matrix and 1-1.7% per expert layer against exact arithmetic. Perplexity on this repository's test texts (7,510 tokens): 4.63, against 4.66 for an INT8 version of the same model in plain vLLM. The 4-bit file has 4.65, the 3-bit file 4.68, the 1.75-bit file 4.96.

GLM-5.3-Flash at 4.1 bits and NemoChonk Flash at 3.5 bits have the same error per matrix, and 0.4-1.6% per expert layer. Writing and scoring the same text agree to 0.01-0.04 per token. The same goes for Muse Glimmer and Hy4.1 Flash. They were not compared with the original weights.

The Agent-Venus file was compared with the original weights by FITQ's own `fitq eval`, without this plugin: KL divergence 0.013 per token, the same most likely token for 96.5% of tokens (code 98.7%). With the plugin, writing and scoring the same text differ by 0.056 per token on average over twelve texts, more than for the models above. The largest differences are in stories. The drafter does not cause it; what does is still open.

### FITQ 1.0

The kernels multiply with 8-bit inputs, as the format's 8-bit route describes. Against exact arithmetic that is about 1% error per matrix and 1-3% per expert layer. Whole models were compared with the same weights run by plain PyTorch. Both pick the same most likely token for 98-99.8% of tokens on the three Gemma models (scored on chat answers), and for 97-99% on Inkling, Muse and Qwen3.8 27B (scored on documents). Not compared this way: Qwen4, Flash-Next, DeepSeek, GLM-5.3-Flash and both NemoChonk models. For GLM-5.3-Flash there is another check: on the quantizer's own test texts (up to 1,928 tokens) it reaches a perplexity of 3.150, the model file's card states 3.122.

The loader stops if any matrix in the file or any parameter of the model is left over, so a naming mistake can't turn into a model that quietly talks nonsense.

## Limits

- The dense/MoE core supports TP=1, 2 and 4 with pipeline parallelism. Shards must preserve FITQ tile, sign and rotation boundaries; EP, DP, sequence parallelism and context parallelism are not supported. `int8row` Engram tables have CPU-tested TP head-range adapters. DSpark/vision/draft TP has explicit CPU guards for the native separate-safetensors draft contract, including relay-free target PP partitions (DeepSeek-V4.1 e.g. `20,20`). DeepSeek-V4.1 vision/aligner is adapted for TP=2/4 in the default weights encoder mode (heads divisible by TP): the loader reads only each rank's local `int8row`/`exact` slices, casts `image_*` vectors, and skips the tower on later PP stages/text-only loads. Other active vision models, `--mm-encoder-tp-mode data`, relay-crossing TP partitions, batch-sharded sampling TP, in-checkpoint/unpacked FITQ draft TP and Q6_K TP>1 remain rejected. These guards are not multi-rank GPU validation; see [docs/gpu-ds-vision-validation.md](docs/gpu-ds-vision-validation.md). padded/added-vocabulary heads, `FITQ_EDIT` and model-specific adapters still need TP-specific adapter work or validation. See [docs/kernel-parity.md](docs/kernel-parity.md#tensor-parallelism).
- bf16 only. `packedrow` tables are not supported (including 4-bit Engram tables).
- DeepSeek-V4.1 SM80 KV uses FP8 V4 records (`auto`, `fp8`, `fp8_ds_mla`) or plain BF16 (`bfloat16`); `nvfp4_ds_mla` is rejected.
- FITQ 2.0: activation blocks of 128 inputs only (the format's standard), of the extra features a file can require (`required_features`) only `output_mask`, no partial or trimmed files.

## Documentation

| | |
|---|---|
| [docs/running.md](docs/running.md) | Options for each model, weight edits and LoRA adapters |
| [docs/models.md](docs/models.md) | How each model is built and what it needed |
| [docs/adding-models.md](docs/adding-models.md) | Adding a model, checking it, common problems |
| [docs/kernel-architecture.md](docs/kernel-architecture.md) | How the kernels work |
| [docs/kernel-findings.md](docs/kernel-findings.md) | What made them faster, what didn't, and a comparison with other 4-bit formats |
| [docs/testing.md](docs/testing.md) | CPU unit tests, build check and GPU validation plan |
| [docs/gpu-ds-vision-validation.md](docs/gpu-ds-vision-validation.md) | DeepSeek-V4.1 vision GPU validation plan (PP4/TP1 gate, TP2×PP2) |
| [docs/runbook.md](docs/runbook.md) | Install, build and switch runbook |
| [docs/kernel-parity.md](docs/kernel-parity.md) | Runtime/kernel coverage, differences and known limitations |

## Licence and credits

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The FITQ format, its specification and the reference decoders in `third_party/fitq/` are by [Morrowmake](https://github.com/Morrowmake/fitq). [mattbelli's FITQ kernels](https://github.com/mattbelli/ds41-flash-3x80gb) were useful reading.
