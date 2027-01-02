# Model notes

How each supported model is built, how its FITQ file stores it, and what the plugin does specially for it. Facts come from the models' `config.json`, one FITQ file per model and vLLM's model code (December 2026). Another FITQ file of the same model may use other codes per matrix. How to start them: [running.md](running.md).

| Model | Layers | Hidden | Feed-forward | Special plugin code | Drafter |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | 40 | 5,120 | 384 experts, 6 per token, + 1 shared | `deepseek41.py`, `q6k_table.py`, `engram.py`, `ds_kv.py`, `dspark.py`, `vision.py`, `tp_guards.py` | DSpark, in the file or separate (safetensors/FITQ 1.0) |
| GLM-5.3-Flash | 45 | 4,096 | 3 layers: dense; 42 layers: 288 experts, 8 per token, + 1 shared | `glm5next.py`, `sparse_mla.py`, `kernels/fp8_index.cu` | DFlash2, separate, safetensors |
| Inkling 2 Mini | 24 stored, 48 run | 2,304 | 128 experts, 8 per token | `inkling.py`, `dflash2.py` | DFlash2, separate FITQ file |
| NemoChonk Nano 95B-A7B | 40 | 3,072 | 28 layers: 512 experts, 10 per token, + 1 shared; 4 layers: dense | `mistral5.py`, `dflash2.py`, `kernels/fp8_index.cu` | DFlash2, separate, safetensors |
| NemoChonk Flash 422B-A24B | 52 | 5,632 | 36 layers: 512 experts, 10 per token, + 1 shared; 4 layers: dense | the same, and `from_ml5_fitq.py` | MTP, in the file |
| Hy4 Flash, Hy4.1 Flash (2.0 only) | 42 | 3,072 | 1 layer: dense; 41 layers: 512 experts, 16 per token, + 1 shared | `hy4flash.py`, `hy4dfly.py`, `sparse_mla.py`, `kernels/fp8_index.cu` | DFly, in the file |
| Muse Glimmer 1.5 30B | 52 | 6,656 | dense | none | DFlash2, separate, safetensors |
| Qwen4-35B-A3B | 40 | 2,048 | 256 experts, 8 per token, + 1 shared | `qwen4_table.py` | MTP, in the file |
| Qwen3.8-Flash-Next | 48 | 2,560 | 512 experts, 10 per token, + 1 shared | `qwen4_table.py` | MTP, in the file |
| Gemma 4 31B | 60 | 5,376 | dense | none | Google's MTP drafter, separate, safetensors |
| Gemma 4 12B | 48 | 3,840 | dense | none | Google's MTP drafter, separate, safetensors |
| Gemma 4 26B-A4B | 30 | 2,816 | dense part + 128 experts, 8 per token | none | Google's MTP drafter, separate, safetensors |
| Qwen3.8 27B | 64 | 5,120 | dense | none | MTP, in the file |

## DeepSeek-V4.1-Flash-1214

**Attention.** One K/V head of 512, 64 query heads. Every layer has a sliding window of 128 tokens. Beyond it, layers read a compressed store of the older context:

| Layers | `compress_ratios` | Older context |
|---|---|---|
| 0-1 | 0 | none, only the window |
| 2-19 | 2 | written by layers 2, 8 and 14, two tokens per entry; each layer reads the latest one before it (or its own) |
| 20-39 | 1 | written by layer 20, one entry per token |

- An indexer picks the 512 best entries for each token. Layers 2, 8, 14, 20, 24, 28, 32 and 36 have one; the layers after each reuse its choice.
- Layer 20 also picks 2,048 candidate blocks of 8 entries. The indexers of layers 24-36 look only inside those.
- **Splitting over cards:** layers 21-39 need layer 20's store, so it has to be relayed to every later card. vLLM allows that only for newer cards. `allow_relay()` adds it for the A100.
- Once more than 512 entries are stored, repeated long prompts vary slightly in score. vLLM's prompt selection returns the same set in a varying order.

**Experts.** 384 per layer, 6 per token, inner size 2,304. SiLU gate with hard limits: `swiglu_limit` 10 caps *values* inside an expert, not the number of experts. One shared expert per layer.

**Hyper-connections.** Four parallel hidden states (`hc_mult` 4) are mixed before and after each attention and expert block. Those weights are small and unquantized.

**N-gram tables (engram).** Layers 1 and 14 each look up the last 2, 3 and 4 tokens in a hash table: 3 sizes x 8 heads = 24 rows of 256 numbers per token; 384 million rows per table. The published file leaves the tables out; `EngramOnDisk` then reads them from a Q6_K GGUF file on the SSD (`FITQ_ENGRAM_TABLE`, about 150 GiB together, TP=1 only). A file may also carry them as `int8row` records (about 184.5 GiB together), which the plugin reads directly: by default (`VLLM_ENGRAM_PLACEMENT=auto`) from host RAM when they fit, else from the file on SSD through a host-RAM row cache (`VLLM_ENGRAM_ROW_CACHE_GIB`, 14 GiB per table by default). The SSD cache is set-associative LRU with resident scales, batch dedupe and parallel host reads, and uses vLLM's prefetch side stream on CUDA unless `VLLM_ENGRAM_PREFETCH=0`; counters log to `VLLM_ENGRAM_COUNTER_LOG`. `ssd` and `ram` can be selected explicitly; tables shard by hash-head range under TP. 4-bit `packedrow` tables are rejected. See [engram-prefill.md](engram-prefill.md).

The default-off small-M expert arm (`VLLM_FITQ_MOE_SMALL_M=1`) is described in
[running.md](running.md#deepseek-v41-flash-1214-on-several-cards).

**Weight-memory notes.** `wo_a` is stored packed t4 in the 1214 file but is
unpacked to bf16 because the SM80 attention reads that weight directly; keeping
it packed would need a grouped FITQ kernel and an attention hook (0.469 GiB
per card and stage at TP2). A separate FITQ 1.0 DSpark draft is supported:
`t3` experts, `t4` attention/shared/`main_proj`, exact `wq_a`/`wkv` and the
remaining tensors as shipped (~5.19 GiB). It passed GPU gates at TP2×PP2 on
plugin `b6bc586`: target-token parity 32/32 against the recorded TP2×PP2
stage4 baseline and KV capacity 7.17× at 262K context.

**Drafter (DSpark, `mtp.*`).** Three layers with 128 experts, 3 per token, block size 5. It reads the hidden states entering layers 37, 38 and 39, so those must be on the last card. vLLM numbers its own layers 40-42; their attention sees only the window. Stored unquantized: 53 GiB in the file, 27 GiB on the card as bf16. A separate DSpark directory can be used instead: the target loader skips the in-file `mtp.*` records, and the plugin keeps a separate draft on its own quantization method and loader (`dspark.py`), either the official safetensors draft (`draft_load_config: {"load_format": "safetensors"}`) or a FITQ 1.0 draft folder (`{"load_format": "fitq"}`, with `mtp.*` records mapped in `deepseek41.py`). Both drafter layouts are supported at TP2×PP2 with `VLLM_PP_LAYER_PARTITION=20,20`: the separate FITQ draft passed GPU gates on plugin `b6bc586` (target-token parity 32/32 against the recorded TP2×PP2 stage4 baseline, DSpark active), and the native safetensors draft on an earlier base. For TP>1 the draft must be separate, draft TP must be 1 or the target TP, and the PP partition must need no cross-stage relay (see [tensor-parallelism.md](tensor-parallelism.md#deepseek-v41-adapters)); FITQ drafts at TP=4 and batch-sharded sampling are rejected. See [NOTICE](../NOTICE) for the vLLM interfaces this adapter follows.

**Vision / aligner (DeepSeek-V4.1).** The checkpoint's vision tower (32
ViT layers, hidden 1024, 16 heads, patch 14, downsample 3) and aligner are
ordinary unquantized BF16 vLLM linears (`quant_config=None`); the FITQ file
stores 131 `int8row` records (block linears, patch embed, aligner w1/w2) and
135 `exact` BF16 records (biases, norms, `image_start`/`image_end`/
`image_newline`). `vision.py` plans each target module's TP shard (QKV q/k/v
head slices, merged gate/up halves, column output slices, row input slices,
replicated norms/patch/bias), decodes only that local slice, and casts the
`image_*` vectors to the wrapper's F32 parameters. The tower is built only on
the first PP stage; later stages and text-only launches skip its records
without reading them. Records with no plan fall back to vLLM's own weight
loader. Active TP vision is guarded to DeepSeek-V4.1 weights-mode layouts with
heads divisible by TP (2/4); TP1 works throughout. `--language-model-only`
removal enables the vision path; tokenizer/renderer/processor, `image_url`
requests, placeholder id 129264, `bias_vl` routing and DSpark `bias_vl`
weights are provided by vLLM. The TP2×PP2 `20,20` recipe passed the image
battery (`tests/gpu_vision_battery.py`) on an earlier plugin base, with PP0
about 0.45 GiB per card heavier than text-only; rc2 validation checked 1- and
5-image acceptance, and later stages are unchanged.

**On-card embedding (plugin).** The 1214 file stores `embed.weight` as `int8row`. The plugin keeps each TP rank's local uint8 rows plus fp16 row scales on the card and decodes rows on lookup (`FitqEmbeddingMethod`), instead of dequantizing the whole table to bf16 on every rank: 0.308 GiB saved per card that holds a copy. Decoded bf16 rows are identical to the old `FitqFile.plain` path.

**KV cache on SM80.** The plugin switches Ampere to the 584-byte V4 FP8 MLA records for both the sliding-window and compressed caches (`auto`, `fp8`, `fp8_ds_mla`); NVFP4/FP4 KV is rejected. `--kv-cache-dtype bfloat16` uses plain BF16 rows with a correctness-first attention fallback. The implementation is in `ds_kv.py` and runs on unmodified vLLM; if the shim cannot be installed completely on Ampere, model setup fails with a clear error instead of silently using stock MXFP8/NVFP4 KV records. The FP8 path passed operator parity, CUDA-graph replay and end-to-end gates at TP2×PP2; the BF16 fallback is correctness-only (no speed comparison recorded). The KV layout and sparse-MLA interface follow vLLM's DeepSeek-V4.1 attention path (Apache-2.0); see [NOTICE](../NOTICE).

**Storage in the 3.0 bpw file (`rot` = input / output rotation):**

| Part | Stored as | rot | Runs as |
|---|---|---|---|
| Expert gate + up | t2p5, t3, t3p5 | 1024 / 64, **up half 128** | FITQ kernels |
| Expert down | t3, t3p5, t4 | 64 / 128 | FITQ kernels |
| Shared expert, `wq_b`, `wo_b`, `engram.wkv`, output head | plain8 | 256 or 1024 / 1 to 128 | FITQ kernels |
| `wo_a` | t4 | 1024 / 128 | unpacked to bf16 |
| `indexer.wk` | plain8 (3 of 4) | 512 / 32 | unpacked to bf16 |
| `wq_a`, `wkv`, compressor, router, hyper-connections | unquantized | - | vLLM |

- **A curiosity of this file:** the gate and up halves of every `gate_up` use different output rotations, 64 and 128. A record has room for one and gives the gate half's. `fitqfile.CURIOSITIES` adds the other by the file's signature, and the kernels accept both.
- `wo_a` is applied as 8 blocks, each with its own input. Do not run it as int8 for small batches only: writing and reading the same text then disagree.

## GLM-5.3-Flash

**Four streams.** The hidden state is four parallel streams. Attention and feed-forward each read a learned mix of them and write back to all four.

**Attention.**
- 34 layers use linear attention (KDA): a running state instead of a growing cache. vLLM's Triton kernels run on an A100 as they are.
- 11 layers (3, 7, ... 43) use latent attention (MLA) with 64 heads and one cached row of 512 numbers per token, without positions. An indexer first picks what each token reads: the best 512 groups of four tokens, plus the tokens that don't fill a group yet.

**The indexer** merges four tokens' keys into one, weighted by learned gates, rotates it and stores it in FP8. 32 query heads score every group. vLLM needs FP8 instructions and DeepGEMM for that. On an A100 the plugin uses `kernels/fp8_index.cu` for the keys and queries, with vLLM's rounding and cache layout, and scores as for NemoChonk. A group can start in one step and end in a later one. Its first members then come from a small ring per request, so the keys are the same however a prompt is cut up.

**The sparse attention** has no A100 version in vLLM either. `sparse_mla.py` gathers each token's rows (at most 2,176) and multiplies them in bf16 with fp32 sums; the softmax weights are split into two bf16 numbers, because one would be too coarse. It also handles short prompts: vLLM's dense path for those would reserve 6.4 GiB.

`tests/test_pools.py` compares all of this with PyTorch, including prompts cut at random places.

**Two cards.** vLLM switches off splitting this model by layers, because a layer leaves the last part of its stream update to the next one, and that part would get lost between cards. The plugin's version finishes the update before sending, and passes on the inner states the drafter reads.

**Storage in the 3.5 bpw file:** experts t3 to t5, rot 1024/128. Linear attention, shared experts and the larger attention matrices are plain8 in the first layers and t4 to t6 later; output head plain8. The indexer and the projections into the latent space are unquantized. The built-in MTP layer is in the file but not loaded.

## Inkling 2 Mini

**Looped layers.** Layers 6-17 run three times, so 24 stored layers make 48 visits. Small controllers in those layers steer each pass. Consequences:
- each visit has its own K/V cache
- a drafter's layer numbers count visits, not stored layers

**Attention.** 24 query heads and 8 K/V heads of 128. Learned relative positions (`wr_du`, reach 1,024) instead of rotary ones. Short convolutions over 4 tokens on K and V and at the attention and expert blocks. Window of 1,024 tokens, except full attention in layers 5, 11, 17 and 23.

**Experts.** 128 per layer, 8 per token, inner size 1,152, no shared expert. Soft limits (tanh): 4 on the gate, 25 on up. Final logits have a soft limit of 30. Token embeddings are normalized.

**Storage in the 4.70 bpw file:** experts t3 to t6, mixed within a layer, rot 256/128 (gate + up) and 128/128 (down). Attention and output head plain8.

**In the plugin:** vLLM's model brings its own expert layer and quantization config, and `inkling.py` replaces both. Attention matrices are unpacked, because vLLM multiplies parts of them directly.

**Drafter:** `dflash2.py` adds three things vLLM's DFlash2 lacks: layer numbers without the usual +1, the soft limit after the selector's correction, and normalized embeddings. Without the last one almost no draft is accepted.

## NemoChonk Nano 95B-A7B (Mistral 5)

vLLM calls the architecture Mistral 5. The checkpoint counts attention and feed-forward parts separately (72), vLLM and the FITQ files together (40 layers).

**Three streams.** The hidden state is three parallel streams. Each part reads a learned mix of them and writes back to all three with learned weights.

**Attention.**
- 32 layers use linear attention (gated delta net): a running state instead of a growing K/V cache. Each token has three key/value pairs.
- 8 layers (3, 7, 12, 17, 22, 27, 32, 36) use full attention with 16 query heads and one K/V head of 256, without positions. An indexer first picks the 2,048 best earlier tokens for each token.

**The indexer** scores every earlier token: 4 query heads against one 128-number key, both in FP8. vLLM does that with DeepGEMM, which refuses the A100. The plugin brings its own:
- keys and queries become FP8 in software (`kernels/fp8_index.cu`), with the same rounding and scales; the key cache keeps vLLM's layout
- while writing, vLLM's own A100 kernels for DeepSeek V4.1 score and select; they can read these FP8 keys
- prompts use one Triton kernel for the scores of all heads. It multiplies in fp16, which holds FP8 numbers exactly, and adds in fp32, so nothing is lost
- `tests/test_index.py` compares the selection with a brute-force search in fp64

**Experts have no gate.** Inner size 4,096 on a 768-wide version of the hidden state; activation `relu(16 * tanh(x / 16))` squared. In the file, `gate_up` holds only the up matrix.

**Storage in the 4.0 bpw file:** experts t3p5 and t4, rot 256/128 (up) and 1024/128 (down). Linear attention, shared experts, dense layers and output head plain8. The indexer, the K and V matrices of full attention and the projections to and from the 768-wide space are unquantized.

**The 3.15 bpw file (FITQ 2.0)** uses the names of the model's Hugging Face version; `nemochonk_names.py` translates them when the file is opened. It also needs the feature `output_mask`, which the format's specification does not describe (as of 2026-12-31). What it means follows from the loader that comes with the file:
- `X.pre_mask` is not a mask but the matrix X itself, an ordinary FITQ record.
- `X.output_mask` has one byte per output of X. 1: nothing changes. 0: the output is always 0. It applies last, after the output rotation and the signs, so it cannot be merged into the row scales.
- It is used for first matrices (`w1`) of experts and feed-forward parts. The rows it switches off are nearly 0 in the 4.0 bpw file too, 1-11% of an average row in those we compared.

**In the plugin:**
- vLLM builds the linear attention without a quantization config; `use_stored_linear_attention()` hands it ours.
- The model asks for an output head in fp32, which vLLM allows only for unquantized heads. Ours sums in fp32 and stores bf16.
- vLLM's image wrapper doesn't report which weights it loaded, so the loader marks all parameters first and looks for leftover marks.

**Drafter:** vLLM's Mistral 5 can't feed drafters that read inner states, so `expose_states()` adds that. Drafters for this model differ in what they read; `drafter_layers()` translates `tap_mode` `readout` (the normalized input of an attention layer) and `block_readout`. For the second we found no definition and assume the state as the next layer reads it.

**Speed:** a step is about 1,800 small operations and the card is never idle. Checking 8 tokens instead of 1 takes twice as long, because each brings its own experts and the linear attention goes token by token. Hence only 4 drafts.

## NemoChonk Flash 422B-A24B (Mistral 5)

Built like the Nano: 40 layers with linear attention and 12 with sparse attention, whose indexer has 8 query heads.

**Experts of different sizes.** The author of the 3-bit version removed inner values that no output uses, separately for each expert: 1,664 to 7,168 are left. A FITQ file can say so, because every matrix has its own shape. In the kernel each expert has its own size next to its input rotation (`ExpertMat::rots_in`), and the largest one decides the size of the buffers.

**The 1.0 file** is made by `from_ml5_fitq.py`: experts t3 (rot 128/64 and 64/128) copied bit by bit; linear attention, shared experts, dense layers, output head and the outer matrices of sparse attention as plain8; the rest unquantized.

**The 2.0 file** numbers its layers with gaps, 0 to 91 for vLLM's 0 to 51. The plugin gets vLLM's number by counting the attentions. The small matrices around the experts (`routed_expert_down_proj`, `routed_expert_up_proj`) are packed there and unpacked while loading, because vLLM builds them unquantized.

**Built-in drafter:** one layer with sparse attention and its own experts. vLLM lends a drafter the model's word table, which is on the other card when the model is split. `FitqMistral5MTP` loads a second copy there (2.75 GiB).

## Hy4 Flash and Hy4.1 Flash

The two main models have the same settings; the drafters differ.

**Four streams**, mixed before and after each part of a layer. vLLM's fused kernel for that is built without an A100 version; its Triton kernels take over.

**Attention.** All 42 layers use latent attention (MLA) with a learnable sink per head: one more term in the softmax whose value is zero. 30 layers see the last 512 tokens. 12 are sparse: an indexer merges four tokens' keys into one and picks 511 groups. vLLM uses FlashMLA for the attention and DeepGEMM for the scoring, and neither runs on an A100. `hy4flash.py` replaces both, the attention with the method of `sparse_mla.py`, the indexer with the FP8 keys and the scoring we use for GLM-5.3-Flash.

**N-gram tables:** four, of 165 million rows of 96 bf16 numbers, read by layers 1, 11, 21 and 31. vLLM would hold a table twice while loading; the plugin takes over the loaded tensor instead.

**Selection cache.** The indexer has a fixed number of places for new keys per step, and not all are always used. vLLM lays the caches of different layers over each other, so an unused place must not write anywhere, not even to vLLM's reserved page 0.

**Built-in drafter (DFly):** five unquantized layers that write a block of guesses at once. Each reads the cache of a sparse layer of the model (25, 29, 33, 37, 41). `hy4dfly.py` tells vLLM that a FITQ model may use it and gives its layers our attention. Version 2.1 in Hy4.1 feeds the model's last state into the first three places instead of one, and corrects the logits instead of the states. vLLM has the code for both.

## Muse Glimmer 1.5 30B

- Dense, SiLU gate, inner size 19,968. 32 query heads, only 2 K/V heads of 128.
- Every fourth layer (3, 7, 11, ...) has full attention **without** positions (`layer_rope_theta` 0). The others use a window of 2,048.
- Attention has an output gate, `self_attn.gate_proj`. vLLM renames it `output_gate_proj`; the plugin follows vLLM's rename rules.
- Final logits: multiplier 0.196, soft limit 20.
- **Storage in the 4.5 bpw file:** feed-forward t4 and t5, attention t5 and t6, `o_proj` t6 with rot 4096/128, output head plain8.
- The folder needs `processor_config.json` from the original model.

## Qwen4-35B-A3B and Qwen3.8-Flash-Next

Same family; Flash-Next is the larger one.

| | Qwen4-35B-A3B | Flash-Next |
|---|---|---|
| Expert inner size | 512 | 640 |
| N-gram table | 160 million rows of 128, about 19 GiB, on the card by default | 320 million rows of 160, about 48 GiB, on the SSD |
| Maximum context | 1M | 262K |

- Three of four layers use linear attention, which keeps a running state instead of a growing K/V cache. Every fourth uses full attention with an indexer that picks 2,048 entries.
- Four hyper-connection streams.
- One n-gram lookup, at layer 2. The file stores the table as int8 rows with a scale each. `qwen4_table.py` keeps them that way, on the card or on the SSD.
- **Storage (Qwen4, 4.0 bpw):** experts t3 to t5, linear attention t4 to t6 or plain8. The shared expert and the K and V matrices are unquantized.
- **Storage (Flash-Next, 3.25 bpw):** experts t3, t3p5 and a few t4, attention plain8. Shared expert, K and V unquantized.

## Gemma 4 31B

- Dense, GELU gate, inner size 21,504. Window of 1,024 tokens; every sixth layer (5, 11, ...) has full attention with a larger head size (512 instead of 256) and 4 instead of 16 K/V heads.
- `attention_k_eq_v`: in the ten full-attention layers K and V share one matrix, stored as `k_proj` only.
- **Storage in the 4.0 bpw file:** t3 to t6, output head plain8.
- Output head tied to the embedding in the original. Final logits have a soft limit of 30.
- **All Gemma 4 chat models are lost on raw text:** they score plain documents at -3 to -8 per token, in vLLM as in llama.cpp, and there every rounding difference grows. Test them on chat answers.

## Gemma 4 12B

- Dense, built like the 31B: inner size 15,360, full attention in every sixth layer.
- No separate image or audio model. Small projections feed picture patches and sound straight into the language model; the plugin leaves them to vLLM.
- The FITQ folder we used lacks `processor_config.json`; take it from the original model.
- **Storage in the file we used (about 6.5 bpw):** feed-forward t6, attention mostly plain8, output head plain8.

## Gemma 4 26B-A4B

- Attention as in the 31B: window of 1,024 tokens, full attention in layers 5, 11, 17, 23 and 29 with larger heads and shared K and V.
- Every layer runs a dense part (inner size 2,112) **and** 128 experts (inner size 704, 8 per token) side by side, with separate norms. vLLM folds the per-expert output scale into the router weights.
- Experts use a **GELU gate, tanh form** (`gelu_tanh` in the kernel), unlike the other models here.
- The full-attention layers have 8,192 inputs to `o_proj`, stored with **rot_in 8,192**. The format only promises 4,096; `input.cu` does the extra doubling.
- **Storage in the 4.0 bpw file:** experts t3 to t6, rot 256/64 (gate + up) and 64/128 (down). Attention and dense part t6 or plain8, output head plain8.

## Qwen3.8 27B

- Dense, SiLU gate, inner size 17,408. Three of four layers use linear attention, every fourth full attention with 24 query and 4 K/V heads.
- No n-gram table, no hyper-connections. Runs without special code.
- **Storage in the 4.00 bpw file:** t3 to t6, drafter t4, output head plain8.
