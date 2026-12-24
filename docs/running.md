# Running models

Every model needs these options:

    vllm serve MODEL_DIR --quantization fitq --load-format fitq --dtype bfloat16

`MODEL_DIR` is a folder with one `.fitq` file plus the model's config and tokenizer files. The rest of this page lists what to add per model: the parsers for reasoning and tool calls, and the drafter. In all of them you can also set the usual vLLM options, such as `--max-model-len` or `--gpu-memory-utilization`.

**Always use a drafter if there is one.** The kernels check several guessed tokens in about the time of one. For models with experts more guesses cost more, so try two or three values of `num_speculative_tokens`.

The first start of a model takes minutes, because vLLM compiles and caches. Later starts are much shorter.

## Drafter in the same file

Qwen3.8 27B:

    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

Qwen4-35B-A3B, n-gram table on the card (20 GB). With `{"disk_offload": true}` it stays on the SSD: less memory, slower prompts:

    --engram-config '{"cpu_offload": false}' \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}'

Some Qwen4 folders also need `--trust-remote-code`. Read their code first.

Qwen3.8-Flash-Next, n-gram table (48 GB) on the SSD:

    --engram-config '{"disk_offload": true}' \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}'

## Separate drafter

`draft_load_config` says how the drafter is stored: `safetensors`, or `fitq` if it is a FITQ file too.

Gemma 4 12B, 26B-A4B and 31B, each with Google's drafter of the same size (`gemma-4-12B-it-assistant` and so on). For the 12B and 26B-A4B, 8 tokens are faster on code and slower on prose:

    --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 4, "draft_load_config": {"load_format": "safetensors"}}'

Muse Glimmer 1.5 30B, with `Muse-Glimmer-1.5-30B-assistant`. The folder needs `processor_config.json` from the original model:

    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 7, "draft_load_config": {"load_format": "safetensors"}}'

Inkling 2 Mini, with a DFlash2 drafter stored as FITQ:

    --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 7, "draft_load_config": {"load_format": "fitq"}}'

## NemoChonk Nano 95B-A7B (Mistral 5)

The A100 has no FP8, so the attention's cache must be bf16, and vLLM must not compile its FP8 kernels in advance. `--config-format fitq` is ours: it reads Mistral's `params.json` for the model and `config.json` for the drafter.

    --config-format fitq --tokenizer-mode mistral \
    --kv-cache-dtype bfloat16 --kernel-config '{"enable_jit_warmup": false}' \
    --reasoning-parser mistral --enable-auto-tool-choice --tool-call-parser mistral \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 4, "draft_load_config": {"load_format": "safetensors"}}'

We use the drafter `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`. vLLM logs that it doesn't know the model type `nemochonk`; that is harmless.

## NemoChonk Flash 422B-A24B (Mistral 5) on two cards

The 3-bit version we use (`fitq_t3` with a `manifest.json`) comes in a layout of its own. Turn it into an ordinary FITQ file once; this copies the experts unchanged and stores the other large matrices in 8 bits. It takes one GPU, about 13 minutes and 155 GB of disk:

    python -m vllm_fitq.from_ml5_fitq SOURCE_DIR MODEL_DIR

Text only, with the built-in drafter:

    export VLLM_PP_LAYER_PARTITION=30,22
    ... --pipeline-parallel-size 2 --gpu-memory-utilization 0.97 --language-model-only \
        --config-format fitq --tokenizer-mode mistral \
        --kv-cache-dtype bfloat16 --kernel-config '{"enable_jit_warmup": false}' \
        --reasoning-parser mistral --enable-auto-tool-choice --tool-call-parser mistral \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

That leaves room for about 136,000 tokens of context, shared by all requests.

## GLM-5.3-Flash on two cards

3.5 bits per weight, split by layers. The first layers are stored more precisely than the last, so the second card gets one more, and the drafter. vLLM's trial step would try a video that doesn't fit, so video is switched off:

    export VLLM_PP_LAYER_PARTITION=22,23
    ... --pipeline-parallel-size 2 --gpu-memory-utilization 0.97 \
        --limit-mm-per-prompt '{"image": 4, "video": 0}' --kernel-config '{"enable_jit_warmup": false}' \
        --reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47 \
        --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 4, "draft_load_config": {"load_format": "safetensors"}}'

We use the drafter `incoai/GLM-5.3-Flash-DFlash2`. The model always thinks; `"reasoning_effort": "low"` in a request keeps it short.

## DeepSeek V4.1 Flash on several cards

The FITQ file leaves out the two n-gram tables (about 150 GiB). The plugin reads them from a GGUF file that stores them as Q6_K. Keep it on a fast SSD:

    export FITQ_ENGRAM_TABLE=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q6_K.gguf_file

Three cards, no drafter (3.0 bits per weight):

    export VLLM_PP_LAYER_PARTITION=13,14,13
    ... --pipeline-parallel-size 3 --gpu-memory-utilization 0.95 \
        --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41

Four cards with the built-in drafter. The last card must hold layers 37 to 39:

    export VLLM_PP_LAYER_PARTITION=12,12,11,5
    ... --pipeline-parallel-size 4 --gpu-memory-utilization 0.95 \
        --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}' \
        --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41

If a row of the table can't be read, the server stops instead of answering wrongly.

The file stores the drafter in fp32, 53 GiB. A copy at half the size, with exactly the same values, shortens every start:

    python -m vllm_fitq.drafter_copy MODEL_DIR

The loader finds it in the model folder, or through `FITQ_DRAFTER_COPY=FILE`. With the model and the copy on two drives, both are read at once.

## Weight edits

Some fine-tunes change only the outputs of a few matrices, and publish that as a small file of directions and strengths instead of new weights. The plugin applies such a file to a FITQ model while it runs:

    export FITQ_EDIT=/path/to/edit.safetensors

The file holds `basis.layer{N}` and `strength.layer{N}.{module}`, for `W' = W - s * B * B^T * W`. The server stops if an edit doesn't find its matrix. Speed is practically unchanged. Tested with DeepSeek V4.1 Flash; `tests/test_edit.py` compares edited matrices with the exact result.

## Checking a server

    python tests/speed.py PORT          # writing and prompt speed
    python tests/test_decode.py PORT    # does writing agree with reading the same text?
