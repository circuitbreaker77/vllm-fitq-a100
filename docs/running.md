# Running models

Every model needs these options:

    vllm serve MODEL_DIR --quantization fitq --load-format fitq --dtype bfloat16

`MODEL_DIR` is the model's folder: one `.fitq` file (FITQ 1.0) or `fitq_manifest.json` and its safetensors files (FITQ 2.0), plus the model's config and tokenizer files. The options are the same for both. The rest of this page lists what to add per model: the parsers for reasoning and tool calls, and the drafter. In all of them you can also set the usual vLLM options, such as `--max-model-len` or `--gpu-memory-utilization`.

**Always use a drafter if there is one.** The kernels check several guessed tokens in about the time of one. For models with experts more guesses cost more, so try two or three values of `num_speculative_tokens`.

The first start of a model takes minutes, because vLLM compiles and caches. Later starts are much shorter.

## FITQ 2.0 files

Nothing to set: if the folder has a `fitq_manifest.json`, the plugin reads it as FITQ 2.0, otherwise it looks for the one `.fitq` file. All shards must be complete; a missing or short file stops the start with its name. Development snapshots (`2.0-dev`) use the same format and load too.

Features that a file can list under `required_features`:

| Feature | |
|---|---|
| `output_mask` | supported: some outputs of a matrix are always 0 |
| `exact_block_float` | not supported |
| any other | not supported |

Refused, with a message: files that require an unsupported feature, activation blocks other than 128 inputs (also `null`, one scale per token), and partial or trimmed files.

The Qwen4 n-gram table may be stored unquantized (`exact`, 38 GB instead of 20 GB). Both places work, on the card and on the SSD.

In 2.0 files even small layers are packed. The plugin unpacks layers of up to 2 million weights to bf16, because its three launches take longer than reading the extra bytes.

### Qwen4-35B-A3B

Tested with [Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw), with the same options as the 1.0 file:

| Table | Model on the card | Writing, essay / code / JSON | Prompt of 26K tokens |
|---|---|---|---|
| on the card, `{"cpu_offload": false}` | 56.5 GiB | 190 / 222 / 242 tok/s | 9,100 tok/s |
| on the SSD, `{"disk_offload": true}` | 18.6 GiB | 180 / 211 / 228 tok/s | 6,100-6,400 tok/s |

Loading took 47-76 s. Two versions of Qwen4's built-in drafter are around, and this file has the weaker one: 2.48 tokens per step instead of 2.81. The separate drafter `RadixArk/Qwen4-35B-A3B-Dflash2` reaches 3.17:

    --hf-overrides '{"aux_hidden_state": "hc_mix"}' \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 7, "draft_load_config": {"load_format": "safetensors"}}'

It is the better choice for code, JSON and maths: 466 / 464 / 473 tok/s with thinking off. For essays the built-in one is a little faster. The override matters: without it the drafter reads the wrong state and guesses worse. It works for 1.0 files of Qwen4 as well.

**A smaller file with a better drafter:** [wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5](https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5), 37 GB, experts at 3 bits, same options. It has the better version of the drafter (2.80 tokens per step) and the n-gram table in FP8, which vLLM's own code reads:

| | |
|---|---|
| Writing, essay / code / JSON | 210 / 270 / 263 tok/s |
| Prompt of 27K tokens | 8,900-9,300 tok/s |
| Model on the card | 35.0 GiB |
| Perplexity on the test texts | 4.68 (3.75-bit file 4.63, INT8 4.66) |

The table has to stay on the card with this file (`"cpu_offload": false`); the SSD option was not tried.

**The smallest:** [Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw), experts at 0.75 to 3 bits, writes 261 / 251 / 251 tok/s. Its perplexity is 4.96. The model takes 48.7 GiB with the unquantized table on the card, of which about 10 GiB are the model itself.

[BobClawblaw/Qwen4-35B-A3B-FITQ2-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-FITQ2-4bpw) has only the experts in FITQ, at 4 bits, and everything else in bf16, the drafter too (the weaker version). That makes it the slowest at writing, 165 / 177 / 201 tok/s, and the fastest at reading, 9,700 tok/s. It takes 61.2 GiB; perplexity 4.65.

### Muse Glimmer 1.5 30B

Tested with [wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6](https://huggingface.co/wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6), 6 bits, and Meta's drafter `Muse-Glimmer-1.5-30B-assistant`:

    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
    --speculative-config '{"model": "DRAFTER_DIR", "num_speculative_tokens": 7, "draft_load_config": {"load_format": "safetensors"}}'

| | 1.0, 3.8 bits | 2.0, 6 bits |
|---|---|---|
| Writing, essay / code / JSON | 89 / 125 / 150 tok/s | 71 / 90 / 105 tok/s |
| Prompt of 25K tokens | 2,900 tok/s | 2,150 tok/s |
| Perplexity on the test texts | 5.24 | 5.20 |

The model takes 32 GiB with the drafter and writes 39 tok/s without it. The first start takes 260 s, most of it vLLM's preparation for images and video.

Muse thinks at its highest effort by default and may then copy a long prompt into its thinking before it answers. For questions about long texts send `"reasoning_effort": "low"`: with it, both versions found two code words in 102,000 tokens within 100 tokens of answer.

### GLM-5.3-Flash on three cards

Tested with [wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto), 4.1 bits per weight. The weights take 153 GiB with the drafter, so it needs a card more than the 3.5-bit 1.0 file. Options as [there](#glm-53-flash-on-two-cards), except:

    export VLLM_PP_LAYER_PARTITION=15,15,15
    ... --pipeline-parallel-size 3 --gpu-memory-utilization 0.92

| | 1.0, 3.5 bits, two cards | 2.0, 4.1 bits, three cards |
|---|---|---|
| Writing, essay / code / JSON | 78 / 98 / 107 tok/s | 74 / 97 / 119 tok/s |
| Prompt of 25K tokens | 1,900-2,300 tok/s | 4,300 tok/s |
| Steps per second | 35 | 33 |

Loading takes about 105 s, the first start 324 s in all. The key-value cache holds 1.66 million tokens.


### Hy4.1 Flash and Hy4 Flash on four cards

Tested with [wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw) and [Hy4-flash-FITQ2-4bpw](https://huggingface.co/wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw), 208 GB each. Hy4.1 needs a vLLM nightly of 2026-12-24 or later. Each card holds the layers around one of the four n-gram tables (29.5 GiB each), so it takes exactly four cards and this split:

    export VLLM_PP_LAYER_PARTITION=11,10,10,11
    ... --pipeline-parallel-size 4 --gpu-memory-utilization 0.92 \
        --engram-config '{"cpu_offload": false}' --kv-cache-dtype bfloat16 --kernel-config '{"enable_jit_warmup": false}' \
        --limit-mm-per-prompt '{"image": 4, "video": 0}' \
        --reasoning-parser hy_v4 --enable-auto-tool-choice --tool-call-parser hy_v4

With the drafter in the file (DFly), which reads the caches of layers 25 to 41 and needs them all on the last card. In the Hy4.1 file the later layers are larger, so that card needs the higher memory limit:

    export VLLM_PP_LAYER_PARTITION=11,10,4,17
    ... --gpu-memory-utilization 0.96 --speculative-config '{"method": "dfly", "num_speculative_tokens": 4}'

| Hy4.1 Flash | No drafter | DFly 2.1, 4 drafts |
|---|---|---|
| Writing, essay / code / JSON | 48 tok/s | 62 / 82 / 89 tok/s |
| Prompt of 25K tokens | 6,400 tok/s | 5,000 tok/s |
| Room for context, all requests | 3.6 million tokens | 572,000 tokens |

Hy4 Flash with its drafter and 4 drafts: 59 / 82 / 89 tok/s, prompts 5,000 tok/s, room for 761,000 tokens. Without: 48 tok/s, prompts 6,600 tok/s.

Use the drafter for chat and code, and leave it out for long documents: the last card then holds 17 of 42 layers and sets the pace. How much it helps depends on the text. On 50 GSM8K maths questions with 7 drafts, 3.7 tokens per step came out, as many as SGLang reports for the original weights (3.57); on our essay 1.8. Five drafts are as fast as four, seven slower. vLLM does not allow `enable_adaptive_verification` together with a split over cards. It starts in about 250 s.

Checked: perplexity, hidden words in prompts of 5,000 to 113,000 tokens, an image, a tool call, and that writing and scoring the same text agree with 4, 5 and 7 drafts.

### NemoChonk Nano 95B-A7B (Mistral 5)

Tested with the checkpoint of [issue #1](https://github.com/circuitbreaker77/vllm-fitq-a100/issues/1), 3.15 bits, 42 GB. The folder also needs `params.json` of the original model, `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Options as for [1.0](#nemochonk-nano-95b-a7b-mistral-5), but with the drafter in the file:

    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'

| Drafts | Writing, essay / code / JSON | Prompt of 25K tokens |
|---|---|---|
| 2 | 122 / 143 / 130 tok/s | 5,400 tok/s |
| 3 | 109 / 138 / 132 tok/s | 5,400 tok/s |
| none | 93 tok/s | 5,600 tok/s |

Without the drafter the model takes 40.1 GiB. The separate DFlash2 drafter was not tried with this file. vLLM logs errors about `trust_remote_code`, because the folder's `config.json` names Python files; they are harmless, and the option is not needed.

Checked: perplexity 6.07 on the test texts with 2, 3 and no drafts, two code words in a prompt of 125,000 tokens, an image, a tool call, eight users at once, and that writing and scoring the same text agree.

### NemoChonk Flash 422B-A24B (Mistral 5) on three cards

Tested with [Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw), 183 GB. Nothing to convert, but the folder needs the original model's `params.json` and must not have the upload's `config.json`, whose layer types vLLM's parser rejects:

    hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw --exclude config.json --local-dir MODEL_DIR

Text only, with the built-in drafter. Options as for [1.0](#nemochonk-flash-422b-a24b-mistral-5-on-two-cards), except:

    export VLLM_PP_LAYER_PARTITION=22,16,14
    ... --pipeline-parallel-size 3 --gpu-memory-utilization 0.92

| | 1.0, 3.0 bits, two cards | 2.0, 3.5 bits, three cards |
|---|---|---|
| Writing, essay / code / JSON | 68 / 75 / 73 tok/s | 65 / 75 / 69 tok/s |
| Prompt of 25K tokens | 3,200 tok/s | 3,700 tok/s |
| Room for context, all requests | 136,000 tokens | 1.44 million tokens |

It takes about 59 GiB per card and starts in 180 s. The file keeps the drafter's experts in MXFP4, which an A100 cannot multiply. The plugin turns them into 8-bit FITQ matrices while loading (10.5 GiB, 1% error).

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

Agent-Venus 125B-A6B ([FITQ 2.0, 4.0 bits](https://huggingface.co/circuitbreaker77/Agent-Venus-125BA6B-FITQ2-4.0bpw)) is a finetune of Qwen3.8-Flash-Next and takes the same options. The model takes 65.2 GiB on the card. For a full 262K-token chat, add:

    --max-model-len 262144 --gpu-memory-utilization 0.96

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

## DeepSeek-V4.1-Flash-1214 on several cards

A FITQ file may carry the two n-gram (Engram) tables as `int8row` records (about 184.5 GiB together); the plugin reads them directly:

- `VLLM_ENGRAM_PLACEMENT=auto` (default): aggregate host RAM when the full table and scales fit in available memory, otherwise the SSD path.
- `VLLM_ENGRAM_PLACEMENT=ram`: read each TP rank's local row slice into host RAM (the slices partition the table; this model needs roughly 200 GiB usable RAM in aggregate).
- `VLLM_ENGRAM_PLACEMENT=ssd`: keep the table in the file and read local rows on demand through a bounded host-RAM row cache. `VLLM_ENGRAM_ROW_CACHE_GIB` is an aggregate per-table budget across TP ranks, allocated pro-rata by local rows with integer flooring. The default is 14 GiB; an explicit value always wins; 0 disables the cache.
- The SSD cache is 8-way set-associative LRU (`VLLM_ENGRAM_CACHE_WAYS`, default 8), keeps each rank's local scale table in host RAM (`VLLM_ENGRAM_RESIDENT_SCALES=1` default, one read per miss instead of two), dedupes and sorts row IDs in each lookup and runs miss reads on a bounded host worker pool (`VLLM_ENGRAM_FETCH_THREADS`, default 8). `VLLM_ENGRAM_PREFETCH` enables vLLM's Engram prefetch side stream (default on when CUDA is available), so both Engram layers overlap their host fetch with decoder compute; set it to `0` to run inline. Set `VLLM_ENGRAM_COUNTER_LOG=/path/to/file.jsonl` for per-lookup `hits`/`misses`/`reads`/`slots` and timing lines, or `VLLM_ENGRAM_COUNTER_LOG_INTERVAL` for periodic logger lines (default 30 s without a path). `VLLM_ENGRAM_LOOKAHEAD` (default 0, off) enables the advisory cross-chunk prefetcher described in [engram-lookahead.md](engram-lookahead.md). See [engram-prefill.md](engram-prefill.md).
- `VLLM_FITQ_MOE_SMALL_M` (default 0, off) enables the exact small-M expert arm for FITQ 1.0: it runs fused route+convert and the 8/16-row expert tiles when the kernel's own `choose_rows` selects those tiles (decode), and leaves other shapes on the baseline path. Our DeepSeek-V4.1 recipe exports `1`; see [models.md](models.md) and [testing.md](testing.md).

For TP=1/2/4, `int8row` heads use vLLM's prime-sized head ranges. Low-level lookup reads only local heads and IDs; `Engram.embed` and the Ampere column gather perform gathering, with `-1` padding on the last rank. The 4-bit `packedrow` table format is not supported. A file that omits the tables can use an external GGUF Q6_K file through `FITQ_ENGRAM_TABLE=/path/to/table.gguf_file` at TP=1 only; the plugin explicitly rejects Q6_K with TP>1 because row-range sharding is not implemented.

Three cards, no drafter (3.0 bits per weight):

    export VLLM_PP_LAYER_PARTITION=13,14,13
    ... --pipeline-parallel-size 3 --gpu-memory-utilization 0.95 \
        --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41

Four cards with the built-in drafter. The last card must hold layers 37 to 39:

    export VLLM_PP_LAYER_PARTITION=12,12,11,5
    ... --pipeline-parallel-size 4 --gpu-memory-utilization 0.95 \
        --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}' \
        --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41

A separate quantized DSpark draft directory is also supported (and is smaller when the target FITQ file also stores unquantized `mtp.*` weights). Point `speculative_config.model` at the draft folder and give the draft its own loader and quantization; the plugin keeps the draft's own quantization config instead of copying the target's `fitq`, and defaults a separate safetensors draft to `load_format: safetensors`:

    --speculative-config '{"method": "dspark", "model": "/path/to/draft_dir", "num_speculative_tokens": 5, "draft_load_config": {"load_format": "safetensors"}}' \
    --quantization fitq --load-format fitq

A separate FITQ 1.0 DSpark draft uses `load_format: fitq` and is detected from the draft folder's single `.fitq` file; its records use `mtp.*` names and `role: mtp`:

    --speculative-config '{"method": "dspark", "model": "/path/to/draft-fitq_dir", "num_speculative_tokens": 5, "draft_load_config": {"load_format": "fitq"}}' \
    --quantization fitq --load-format fitq

The target loader skips `role: mtp` records when no drafter uses the in-file weights.

**Vision/image input (DeepSeek-V4.1).** The checkpoint's vision tower and
aligner (`vision.*`, `aligner.*`, `image_*` records) are loaded as unquantized
BF16 vLLM linears; the plugin dequantizes each `int8row`/`exact` record only
into the local TP slice. Image input is enabled by removing
`--language-model-only` (the default); keep the default
`--mm-encoder-tp-mode weights` for TP>1 and use the Python frontend (the Rust
frontend is not selected for multimodal). The tower is built only on the
first PP stage; later stages and text-only launches skip its records without
reading them. Example TP2×PP2 image serving (same flags as above plus no
`--language-model-only`):

    export VLLM_PP_LAYER_PARTITION=20,20
    ... --tensor-parallel-size 2 --pipeline-parallel-size 2 --kv-cache-dtype fp8 \
      --max-model-len 262144 --gpu-memory-utilization 0.95 \
      --enable-prefix-caching --max-num-seqs 8 --max-num-batched-tokens 4096 \
      --limit-mm-per-prompt '{"image": 4}' \
      --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
      --exclude-tools-when-tool-choice-none \
      --speculative-config '{"method":"dspark","model":"/path/to/draft_dir","num_speculative_tokens":5,"draft_load_config":{"load_format":"safetensors"}}'

Image prompts enter via OpenAI chat `image_url` (data URL or URL) with the
normal `deepseek_v41` tokenizer/template; image tokens use id 129264 and the
`bias_vl` router path. Optional: `--encoder-cache-size 1024` lowers the
encoder cache to 10 MiB and profiles one max image instead of four; image
weights add about 0.45 GiB per card on the first stage (later stages
unchanged). The TP2×PP2 `20,20` recipe passed the image battery
(`tests/gpu_vision_battery.py`, see [testing.md](testing.md#gpu-checks-l3)) on
an earlier plugin base; rc2 validation checked 1- and 5-image acceptance.

**TP contract guards.** These checks fail before unsupported full weights are read:

- A separate DSpark draft (`safetensors` or FITQ 1.0 with `load_format: fitq`) passes the CPU configuration checks when draft TP is 1 or the target TP, draft PP=1, and target PP is 1 or a layer partition with **no cross-stage cache relay** (for this model, `VLLM_PP_LAYER_PARTITION=20,20`; the default even split is the same). The last stage must start before the first DSpark target layer (layers 37-39 here). A separate FITQ draft is classified by its file having no decoder-layer records; draft weight loading runs outside the draft model's `set_current_vllm_config` scope, so the loader does not rely on the current config's `is_draft_file` flag. FITQ drafts at TP=4 are rejected at config time (packed shared-expert shards can cross 128-wide boundaries); set draft TP=1 or use TP=2.
- In-checkpoint DSpark drafts, implicit FITQ loading and unpacked FITQ draft loading are rejected with TP>1. Unpacked FITQ draft loading is TP=1-only.
- A target PP partition that crosses a cache-relay boundary, EP/DP/context/sequence parallelism and batch-sharded sampling are rejected with TP>1. DeepSeek-V4.1 active vision/aligner is allowed with TP=2/4 when the flattened `vision_n_layers`/`vision_n_heads` config is present, `--mm-encoder-tp-mode weights` is used and heads divide TP; other vision models, data-mode encoders and non-divisible heads remain rejected. Active-vision DSpark TP=2 requires the same layout and a relay-free PP partition (e.g. `20,20`). Text-only limits (`--language-model-only` or zero modality counts) with precomputed MM embeddings disabled still skip vision records.

These checks run on CPU before any weight is read. The validated layout is
TP2×PP2 `20,20` with a separate draft on plugin `b6bc586`: target-token parity
32/32 against the recorded TP2×PP2 stage4 baseline, 1- and 5-image acceptance
in rc2, and an earlier-base image-battery pass with vision on. Relay-crossing
partitions, batch-sharded sampling and the other rejected combinations have no
adapter yet (see [tensor-parallelism.md](tensor-parallelism.md#deepseek-v41-adapters)).

On A100/SM80 the attention KV caches use the 584-byte V4 FP8 MLA record layout for both the sliding-window and compressed caches when `--kv-cache-dtype` is `auto` (default), `fp8`, or `fp8_ds_mla`; no NVFP4/FP4 compressed KV is used. `--kv-cache-dtype bfloat16` selects plain BF16 rows (correctness-first attention fallback; not speed-tested). `nvfp4_ds_mla` is rejected. On Ampere, failure to install or verify the KV shim stops with an error instead of leaving stock MXFP8/NVFP4 KV records active. Other architectures keep upstream KV behavior.

If a row of the table can't be read, the server stops instead of answering wrongly.
Weight reload and sleep/wake hooks are not implemented by the FITQ loader; restart the server instead.

The file stores the drafter in fp32, 53 GiB. A copy at half the size, with exactly the same values, shortens every start:

    python -m vllm_fitq.drafter_copy MODEL_DIR

The loader finds it in the model folder, or through `FITQ_DRAFTER_COPY=FILE`. With the model and the copy on two drives, both are read at once.

## Weight edits and LoRA adapters

Some fine-tunes change a model only a little and are published as a small file instead of new weights. One option applies such a file to any FITQ model while it runs:

    export FITQ_EDIT=/path/to/file_or_folder

The model files stay as they are; without the option you get the original model. The layout is recognized from the file:

| Layout | Tensors | Effect on a matrix W |
|---|---|---|
| Directions per matrix | `basis.layer{N}`, `strength.layer{N}.{module}` | `W - s * B * B^T * W` |
| Directions per block (Mistral 5) | `B.{N}`, `s.{N}` | the same, for every matrix of block N that writes the hidden state |
| LoRA in PEFT format | `...lora_A.weight`, `...lora_B.weight`, with `adapter_config.json` next to it | `W + scale * B * A` |

- Works for quantized and unquantized matrices, on one card or split by pipeline layers. Tensor-parallel layers (`--tensor-parallel-size 2` or `4`) are rejected explicitly.
- The server stops if the file doesn't fit the model or a matrix can't be found. The log says how many matrices were edited.
- Not supported: changes to single experts, DoRA, GGUF adapters, and more than one file at a time. Drafters are not edited.
- `tests/test_edit.py MODEL.fitq FILE_OR_FOLDER` compares edited matrices with the exact result.
- Works with FITQ 1.0 and 2.0 models; for 2.0 it was tested with synthetic edits on Qwen4-35B-A3B. The output head cannot be edited.

Tested with DeepSeek-V4.1-Flash-1214, NemoChonk Nano, Inkling 2 Mini and Qwen3.8 27B.

## Checking a server

    python tests/speed.py PORT          # writing and prompt speed
    python tests/test_decode.py PORT    # does writing agree with reading the same text?
