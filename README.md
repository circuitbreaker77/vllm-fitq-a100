# vllm-fitq-a100

Run [FITQ](https://github.com/Morrowmake/fitq)-quantized models on **unmodified vLLM**, with CUDA kernels tuned for the A100.

FITQ stores weights in 2 to 6 bits (or plain 8) in a form a GPU can unpack while multiplying. vLLM doesn't read it. This plugin adds it with two options, `--quantization fitq --load-format fitq`: no fork, no patches to install, and vLLM's own model code, drafting, tool calls and image input keep working.

*An independent project, not affiliated with Morrowmake or vLLM.*

## Supported models

Measured on A100 80GB PCIe cards, one request at a time, temperature 0, with the drafter named in [docs/running.md](docs/running.md). One FITQ file was tested per model.

| Model | Type | Bits per weight | Cards | Power limit | Essay / code / JSON, tok/s |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | experts | 4.0 | 1 | 175 W | 209 / 270 / 301 |
| Gemma 4 26B-A4B | experts | 4.0 | 1 | 150 W | 199 / 331 / 349 |
| Inkling 2 Mini | experts | 4.7 | 1 | 175 W | 168 / 237 / 180 |
| Qwen3.8-Flash-Next | experts | 3.25 | 1 | 175 W | 138 / 136 / 188 |
| Gemma 4 12B | dense | about 6.5 | 1 | 150 W | 136 / 245 / 251 |
| NemoChonk Nano 95B-A7B (Mistral 5) | experts | 4.0 | 1 | 175 W | 116 / 156 / 139 |
| Qwen3.8 27B | dense | 4.0 | 1 | 175 W | 94 / 108 / 131 |
| Gemma 4 31B | dense | 4.0 | 1 | 150 W | 80 / 128 / 133 |
| GLM-5.3-Flash | experts | 3.5 | 2 | 175 W | 78 / 98 / 107 |
| Muse Glimmer 1.5 30B | dense | 4.5 | 1 | 200 W | 75 / 101 / 148 |
| DeepSeek V4.1 Flash 1214 | experts | 3.0 | 4 | 175 W | 73 / 152 / 135 |
| NemoChonk Flash 422B-A24B (Mistral 5) | experts | 3.0 | 2 | 175 W | 68 / 87 / 73 |
| DeepSeek V4.1 Flash 1214, no drafter | experts | 3.0 | 3 | 150 W | 56 / 56 / 56 |

Rows at 175 W use the current kernels, the others were measured before their latest speed-up. Speed with a drafter depends on how predictable the text is. Other models may work without changes: see [docs/adding-models.md](docs/adding-models.md).

## Requirements

- NVIDIA A100. The kernels are built for compute capability 8.0 and were only tested on the 80GB PCIe card.
- Linux, and a vLLM version with your model. Developed on the nightly `0.36.0rc1.dev623+g1d2250209` with PyTorch 2.14 and CUDA 13.2. Parts of the plugin hook into vLLM internals, so other versions may need changes.
- To build: `nvcc` of PyTorch's CUDA version and a C++ compiler it accepts (we use GCC 11).

## Install

In the Python environment that has vLLM:

    git clone https://github.com/circuitbreaker77/vllm-fitq-a100
    cd vllm-fitq-a100
    CUDA_HOME=/path/to/cuda python kernels/build.py
    pip install --no-deps -e .

vLLM finds the plugin by itself. Build again after changing PyTorch or CUDA.

## Use

    vllm serve MODEL_DIR --quantization fitq --load-format fitq --dtype bfloat16

`MODEL_DIR` holds one `.fitq` file plus the model's config and tokenizer files. Add the drafter and parser options for your model from [docs/running.md](docs/running.md); the drafter makes most models about twice as fast.

Small published weight changes and LoRA adapters can be applied to any FITQ model at start, without changing its files: `export FITQ_EDIT=FILE_OR_FOLDER`, see [docs/running.md](docs/running.md#weight-edits-and-lora-adapters).

## Accuracy

The kernels multiply with 8-bit inputs, as the format's 8-bit route describes. Against exact arithmetic that is about 1% error per matrix and 1-3% per expert layer. Whole models were compared with the same weights run by plain PyTorch. Both pick the same most likely token for 98-99.8% of tokens on the three Gemma models (scored on chat answers), and for 97-99% on Inkling, Muse and Qwen3.8 27B (scored on documents). Not compared this way: Qwen4, Flash-Next, DeepSeek, GLM-5.3-Flash and both NemoChonk models. For GLM-5.3-Flash there is another check: on the quantizer's own test texts (up to 1,928 tokens) it reaches a perplexity of 3.150, the model file's card states 3.122.

The loader stops if any matrix in the file or any parameter of the model is left over, so a naming mistake can't turn into a model that quietly talks nonsense.

## Limits

- Splitting over cards works by layers (`--pipeline-parallel-size`), not within a layer (`--tensor-parallel-size`).
- bf16 only. `packedrow` tables are not supported.

## Documentation

| | |
|---|---|
| [docs/running.md](docs/running.md) | Options for each model, weight edits and LoRA adapters |
| [docs/models.md](docs/models.md) | How each model is built and what it needed |
| [docs/adding-models.md](docs/adding-models.md) | Adding a model, checking it, common problems |
| [docs/kernel-architecture.md](docs/kernel-architecture.md) | How the kernels work |
| [docs/kernel-findings.md](docs/kernel-findings.md) | What made them faster, what didn't, and a comparison with other 4-bit formats |

## Licence and credits

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The FITQ format, its specification and the reference decoder in `third_party/fitq/` are by [Morrowmake](https://github.com/Morrowmake/fitq). [mattbelli's FITQ kernels](https://github.com/mattbelli/ds41-flash-3x80gb) were useful reading.
