# DeepSeek-V4.1 vision GPU validation plan (not run yet)

Status: **plan updated** (CPU implementation landed; TP2×PP2 is the primary serving target and validation arm; PP4/TP1 is only a diagnostic/fallback when isolating a TP plugin failure).
Use separate validation ports (for example 8020 for PP4/TP1 and 8021 for
TP2×PP2) and an isolated scratch runtime/plugin install so any serving
environment is untouched. Record the power limit (175 W) and SM clock lock for
timing; store logs and evidence outside `/tmp`.

Use synthetic images only (the client script `tests/gpu_vision_battery.py`
generates its own PNGs), no model/tokenizer/data changes. Every step must be
runnable individually; order fast-to-slow and fail early.

## 0. CPU preflight and build (no GPU)

From a clean plugin checkout:

    python tests/run_cpu_tests.py -v
    # optional, on a remote host with vLLM: REMOTE=<host> bash tests/run_dev909_real_vllm.sh
    python -m py_compile vllm_fitq/*.py tests/*.py
    git diff --check

The CPU contract checks cover: DS flattened config guard decisions, DSpark
active-vision relay-free TP contract, PP1/text-only vision record skip, TP2
local slice/decoding for QKV/Merged/Row/Column/Replicated layers, `image_*`
BF16→F32 cast and real dev909 linear classes. They are not GPU evidence.

Build/install into the isolated runtime only (`kernels/build.py`; record
`_fitqk.so` SHA-256). Start a validation server with the usual DS flags minus
`--language-model-only` and without any live-service files. **Run TP2×PP2 first**
(section 1); do not spend the queued all-card slot on a PP4/TP1 pre-gate. Use
PP4/TP1 only if TP2 vision fails in a way that needs isolation from the new
TP-aware plugin guard/loader (state that reason in the report).

## 1. TP2×PP2 (20,20) primary validation (start here)

Boot with `--tensor-parallel-size 2 --pipeline-parallel-size 2`,
`VLLM_PP_LAYER_PARTITION=20,20`, validation port 8021, same model/draft/KV/
Engram/DSpark flags except no `--language-model-only`. Keep default
`--mm-encoder-tp-mode weights` (weights sharded; do not use `data` — the guard
rejects it pending validation and it replicates the full tower per rank).

Checks:
1. **Load/memory**: grep the log with
   `grep -E "Model loading took|vision/aligner|Encoder cache|Memory after warmup|GPU KV cache size|acceptance" "$LOG"`;
   record model load GiB/card, `FITQ: N vision/aligner tensors loaded as local
   TP shards` on PP0 both TP ranks, and `skipped 266 vision/aligner records
   with no live tower on this card` on PP1. Expect PP0 +~0.45 GiB/card over
   text-only (TP2 weights mode), PP1 unchanged; record transient/peak, KV
   blocks/tokens and free GiB/card at util 0.95.
2. **Image correctness/parity**: run `tests/gpu_vision_battery.py` on 8021;
   capture greedy chart token ids/logprobs with `image_parity.py` for the
   primary answer; compare with a text-only baseline/other arm with near-tie
   tolerance (log max/mean |Δlogprob| and same-choice). If a PP4 run is done as
   a fallback, use it as an additional reference. Verify two images,
   different image, cached repeat, and text-only response unchanged vs the
   text-only baseline. Check `multimodal_tokens`/prompt token count matches
   the expected image span (e.g. 512×256 chart = 202 tokens).
3. **Encoder cache/profile**: test default vs `--encoder-cache-size 1024` and
   max-size 2048×2048 image / 4-image batch; record encoder profiling peak,
   encoder cache GiB, transient reserve and no OOM. Confirm PP1 encoder
   runner/cache is absent.
4. **Memory sweep**: util 0.95 → 0.98 (and 0.97 if needed); record free,
   transient, blocks/tokens per card; confirm PP0 vision adds ~0.45 GiB plus
   buffer/cache/profile only, PP1 remains the limiting stage; report 175 W and
   SM clock lock. Stop the server between arms.
5. **DSpark + vision**: image prompt with separate safetensors draft; verify
   draft loads `mtp.*.bias_vl`, no crash/NaN; record acceptance/throughput vs
   text-only and PP4 gate; test an image-only/end-of-prompt image and a
   long-context image prefix; verify encoder-cache hit on repeated image and
   no wrong prefix-cache reuse across two different images.
6. **Regression**: run text-only launch (with `--language-model-only`) and
   confirm CPU/load skip still works, parity with previous baseline, and all
   existing smoke/tool-call/decode/battery checks. Stop servers and confirm
   GPU memory 0 MiB before stopping.

## 2. PP4/TP1 diagnostic/fallback (only if TP2 needs isolation)

Not a pre-gate. Use only if TP2×PP2 vision fails in a way that needs isolation
from the new TP-aware plugin guard/loader (for example a TP shard/load error),
and state that reason in the report. TP1 is already guard-allowed with
`--language-model-only` removed and has the same image/API/DSpark path. Use
partition `10,10,11,9` (last stage starts at 31, holds target layers 37–39
and DSpark) and a validation port, e.g. 8020:

    MODEL_DIR=/path/to/DSV4.1-1214-FITQ
    DSPARK_DIR=/path/to/DSV4.1-1214-dspark
    PORT=8020
    VLLM_PP_LAYER_PARTITION=10,10,11,9 \
    VLLM_ENGRAM_PLACEMENT=ssd VLLM_ENGRAM_ROW_CACHE_GIB=14 \
    <venv>/bin/vllm serve "$MODEL_DIR" \
      --served-model-name dsv41-flash --host 127.0.0.1 --port "$PORT" \
      --quantization fitq --load-format fitq --trust-remote-code --dtype bfloat16 \
      --max-model-len 262144 --gpu-memory-utilization 0.95 \
      --tensor-parallel-size 1 --pipeline-parallel-size 4 \
      --kv-cache-dtype fp8 --enable-prefix-caching --max-num-seqs 8 \
      --max-num-batched-tokens 4096 --enable-logging-iteration-details \
      --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
      --tool-call-parser deepseek_v41 --exclude-tools-when-tool-choice-none \
      --speculative-config "{\"method\":\"dspark\",\"model\":\"$DSPARK_DIR\",\"num_speculative_tokens\":5,\"draft_load_config\":{\"load_format\":\"safetensors\"}}"

Wait for `/health` 200 with short polls (no large blind sleep). Check the log
(`grep -E "Model loading took|vision/aligner|Encoder cache|Memory after warmup|GPU KV cache size|acceptance" "$LOG"`):
- PP0 model load should rise by ~0.9 GiB (full BF16 vision + aligner on one
  card; one rank); PP1–PP3 should not read vision/aligner records.
- Encoder cache/profile line: budget (default 4096 tokens; 1024 with
  `--encoder-cache-size 1024`) and profiled items; no OOM/traceback.
- `image_url` prompt works and answer matches the image. Use the client:

    python tests/gpu_vision_battery.py --url "http://127.0.0.1:$PORT" \
      --model dsv41-flash --out "$RUN_DIR/pp4_vision.json" \
      --expect-regex '(?i)(three|3).*(red|green|blue)'

  The client checks: health; text-only baseline; single 512×256 chart image
  (`image_url` data URL) with colors/circle; two images in one request
  (packed ViT path); a different image gives a different answer; repeated
  chart image (processor/encoder cache); prints prompt/completion/cached token
  usage and latency; stops at the first HTTP/assertion failure.
- DSpark remains enabled: record drafts/draft_tokens/accepted and acceptance
  from iteration logs for the image prompt and compare with a text prompt;
  run `python tests/test_decode.py "$PORT"` and `python tests/speed.py "$PORT"`
  (plus the existing tool-call smoke/parity harness) and record results.
- Save greedy output + logprobs for the chart prompt as the PP4 reference for
  step 2 parity.

## 3. Failure handling / fallback

- If PP4/TP1 passes but TP2 vision fails before image generation (weight
  load/shape error), keep `--language-model-only` on TP2×PP2 and serve vision
  on PP4/TP1 as the functional fallback; fix TP slice plans with the failing
  record name/shape before retrying.
- If TP2 vision runs but parity/answer quality fails, capture PP0/PP1 vision
  load logs, a single-image forward parity check and the failing prompt; do
  not switch defaults until fixed.
- If encoder profile OOMs at util 0.98, retry at 0.95/0.96 and with
  `--encoder-cache-size 1024`; record the chosen headroom rather than
  silently tightening.
