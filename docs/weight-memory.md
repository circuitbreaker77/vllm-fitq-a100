# DeepSeek-V4.1 weight memory: on-card int8row embeddings, `wo_a`, and FITQ DSpark draft

CPU/read-only investigation against the 1214 DeepSeek-V4.1 artifacts. No GPU
or encoder install is part of this change; GPU validation steps are listed at
the end.

## Measured target components (real `model.fitq`, header only)

| Component | Stored code | Loaded before change | TP2 per card/stage |
|---|---|---|---:|
| Routed experts, 40×384×2 | packed `t3` | 190.14 GiB full | 47.574 GiB |
| Attention `wq_b`, `wo_b`, `wo_a` | packed `t4` | 1.36 GiB/stage | 1.358 GiB |
| Attention `wq_a`, `wkv` | exact F32→bf16 | replicated | 0.342 GiB |
| `wo_a` alone | packed `t4` in file, **unpacked bf16** | 2.5 GiB full | **0.625 GiB** (vs 0.156 GiB packed) |
| Shared experts | exact F32→bf16 | 2.64 GiB full | 0.659 GiB |
| Embedding (`embed.weight`) | `int8row` | bf16 1.233 GiB full | **0.6165 GiB** (copy on every card) |
| Head | `plain8` | 0.617 GiB full | 0.308 GiB |
| In-file `mtp.*` | exact F32 | skipped | 0 |
| Engram tables | `int8row` | host/SSD only | 0 |

The target's `embed.weight` is already `int8row` (129,280 × 5,120, u8 plus
fp16 scale per row). Previously `FitqModelLoader` dequantized the whole table
to bf16 on every rank, then `VocabParallelEmbedding` sliced the local rows.
With the new `FitqEmbeddingMethod`, each rank keeps only its own uint8 rows
and fp16 scales: **330,827,520 bytes saved per card copy** (315.5 MiB =
0.308107 GiB); the 1214 TP2×PP2 target has one copy on each of four cards
(PP0 target embedding + PP1 DSpark target-embedding replica), **1.232429 GiB
total**. The decoded rows use the same float32 arithmetic as
`FitqFile.plain` and cast to bf16 at the same point, so the bf16 row values
are bit-identical to the old path (see `test_embedding.py`).

`FitqEmbeddingMethod`:
- claims a `VocabParallelEmbedding` only when the file's embedding record is
  `int8row`, dimensions match, there are no added embeddings, and the local
  TP shard range is non-empty;
- creates `weight_u8` `[local_rows, dim]` uint8 and `row_scale` `[local_rows]`
  fp16 parameters; loads only the local row slice from the memory-mapped file;
- `embedding(layer, ids)` decodes `(u8 - 128) * fp16_scale` in float32 and
  returns bf16; it performs no full-matrix dequant at load and is safe for
  CUDA graph capture (pure indexing/pointwise ops);
- `FitqModelLoader` includes it in the method-owned pass and skips whole-record
  prefetch; the old `plain` path handles non-int8row embeddings unchanged.

## `wo_a`: keeping packed `t4` needs a new grouped kernel path

`wo_a` is stored packed `t4` in the 1214 file (`[8192,4096]`, `rot_in=1024`,
`rot_out=128`), but the plugin still unpacks it to bf16 because the SM80
attention `_o_proj` reads `self.wo_a.weight` directly and requires bf16
(`vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py`,
`DeepseekV41AmpereAttention._o_proj`). Exact measured gap if it stayed packed:
**8,397,824 bytes/layer local** vs **33,554,432 bytes/layer bf16** (TP2) →
**25,156,608 B/layer × 20 layers = 0.468578 GiB/card/stage**; **1.874 GiB**
across four cards (two stages). Across the three DSpark draft layers (separate
checkpoint) the same change would save ~0.09 GiB/card on PP1.

Why this is **not** a loader-only change:
1. The plugin has no grouped projection op. `fitq::linear` (`quant.py`,
   `large.cu`/`small.cu`) applies one input to one or more matrices that share
   the same input. `wo_a` is four (TP2) local groups, each a `[1024,4096]`
   matrix applied to a *different* 4096-wide head-group slice of `attn_out`
   (`attn_out.view(T, groups, -1)[:, g]`). Passing the group slices to the
   existing op requires `G` separate calls (each converting its own input and
   holding its own scratch), and non-contiguous `attn_out` slices need copies;
   a dedicated kernel should read the `[T, groups, 4096]` layout directly.
2. The old in-tree experiment (`docs/kernel-findings.md`) measured a dedicated
   grouped int8 kernel at 52→40 µs for 1 token but **30% slower than bf16 for
   prompts**, and mixing int8/bf16 paths made prefill writing and decode
   reading disagree ("Do not mix"). Any new path must use one arithmetic path
   for all row counts and pass numeric/performance A/B against bf16.
3. `FitqDeepseekV41Config.may_unpack("...wo_a...")` and the
   `get_quant_method` special case must be removed/conditioned together with
   the attention hook; `FitqLinearMethod.create_weights` already handles a
   `ColumnParallelLinear` shard (the TP column plan splits the output rows), so
   the loader side is straightforward once an op exists.
4. Attention hook work (plugin-side): patch
   `DeepseekV41AmpereAttention._o_proj` (and any specialized-decode path that
   uses it) to call the grouped FITQ path with the local groups, then
   `_wo_b_proj`; register a `torch.library.custom_op` with a fake
   implementation for compile/graph capture; support `MAX_ROWS` splitting;
   keep `wo_a`'s `is_bmm`/group metadata. Default must remain bf16-unpacked
   until GPU parity, decode battery, and clock-pinned perf A/B pass.
5. A clean Apache-2.0 implementation is required; do not copy the unlicensed
   in-tree `csrc/fitq` grouped kernel.

## FITQ DSpark draft quantization (Recipe B)

Current state: the target loads with `--quantization fitq --load-format fitq`;
the separate official `DSV4.1-1214-dspark` directory loads as a native FP8
dense + MXFP4 expert safetensors draft (`deepseek_v4_fp8`), TP-sharded with
the target, on the last PP stage. Measured cost is ~4.4 GiB/card on PP1
(~8.8 GiB across the two PP1 cards): ~3.36 GiB/card MXFP4 experts, ~0.9
GiB/card expanded dense FP8 (bf16 dequant copy + packed FP8 GEMV copy),
~0.1 GiB/card Markov/norm. Target outputs are verified by speculative
decoding, so draft quantization changes **acceptance/speed**, not final
target quality; DSpark remains enabled.

The separate FITQ 1.0 drafter path uses a role-aware encoder that writes
the Recipe B artifact (~5.19 GiB) with `t3` routed experts, `t4`
attention/shared/`main_proj`, exact BF16 `wq_a`/`wkv`, and the remaining
exact tensors as shipped. The plugin keeps the draft's FITQ quantization and
loader, maps `model.layers.{40+i}` / `model.main_proj` to `mtp.{i}` /
`mtp.0.main_proj`, loads draft TP2 shards, and accepts the separate FITQ draft
under the same TP/PP guards as the native safetensors draft. A real dev909
CPU boot/loader test and real-layer construction tests pass (33 real-dev909
tests; selected CPU suite 97 tests OK, 3 skips). GPU boot on TP2×PP2 `20,20`
(FP8 KV, Engram SSD/14 GiB, DSpark, 175 W) loaded the draft in 13.4 s with
PP1 model load 53.85 GiB/card (vs 55.54 GiB with the int8row-embedding
baseline, −1.69 GiB/card) and PP1 KV pool 25,835 blocks (1,878,638 tokens,
7.17× @262,144) vs 9,911 blocks / 720,696 tokens / 2.75×; the run was stopped
at health 200 before the acceptance/parity/decode/needle gates, so acceptance
and serving gates remain unverified.

### Encoder selection and source

- Encoder: `Morrowmake/fitq` v1.0.5 (`fitq quantize`, `fitq verify`,
  `fitq eval`; Apache-2.0 code, CC-BY-4.0 spec). It is not installed here and
  the plugin has only the reference decoders; quantization is a GPU
  CUDA/ROCm/Metal job with the calibration corpus. Confirm CLI supports the target code (`t3`; check
  whether `--bits 2.5`/per-role `t2p5` is accepted) before planning a `t2.5`
  arm.
- Source: use the in-file exact-F32 `mtp.0/1/2` records in target
  `model.fitq` (1,224 records, 52.87 GiB disk, values bf16-exact per
  `drafter_copy.py`/README). **Do not** re-quantize from the separate
  official MXFP4/FP8 draft directory: that compounds an existing 4-bit/8-bit
  quantization. No official 475 GiB target download is needed for a
  draft-only artifact.
- Artifact: a small separate FITQ 1.0 file/container (or one `.fitq` per
  draft) with `mtp.*` records and `role: mtp`; omit target embed/head copies
  (they are aliased from the target); include `context_wkv_proj`,
  `main_proj`, norms/router/confidence/Markov tensors as needed. Estimated
  unique draft payload for `t3` experts + `t4` dense is ~2.7–2.8 GiB/card on
  PP1 vs ~4.4 today (~1.6–1.7 GiB/card saved; `t2.5` ~2.0–2.1 GiB/card saved,
  acceptance risk higher). Keep the artifact local; never commit
  weights, containers or calibration data to public repos.

### Plugin / config changes needed

1. **`dspark.py` shim:** for a separate draft that `looks_like_fitq_model`,
   resolve draft quantization to `fitq` (the draft dir's config.json still
   carries the original FP8 block; `FitqConfig.override_quantization_method`
   only claims explicit `fitq`), preserve target fitq, and let/instruct the
   draft loader to use `load_format="fitq"` (do not set safetensors). Update
   `test_dspark.py` and `tp_guards` tests: current `test_fitq_draft_loader_is_rejected`
   and `test_implicit_fitq_draft_loader_is_rejected` encode the old refusal;
   change them only once the quantized-draft loader path exists and is
   tested. Keep TP guards: draft TP=1 or target TP, draft PP=1, relay-free
   target PP partition (e.g. `20,20`), last stage starts before layer 37.
2. **`FitqDeepseekV41Config` / mapping:** current `get_quant_method` forces
   every layer number `>= _decoder_layers()` to `Unquantized*Method` and
   `_base` maps file names assuming `layers.<n>`/`mtp` layout. For a draft-only
   FITQ file with no `layers.*` records, `_decoder_layers()` itself must not
   be used the same way. Add explicit draft-mode mapping:
   - vLLM draft prefixes `model.layers.{num_hidden_layers+i}.*` → file
     `mtp.{i}.*` (or write the draft file with matching names; document the
     chosen convention and test it);
   - `model.main_proj`, `model.markov_head.*`, `model.confidence_head.*`,
     `model.context_wkv_proj` names mapped to the corresponding draft records;
     `context_wkv_proj` may be synthesized/loaded from per-layer `mtp.i.attn.wkv`
     as the native DSpark loader does with `duplicate_context_wkv_weights`;
   - allow `FitqMoEMethod` for draft `RoutedExperts` and `FitqLinearMethod`
     for draft `LinearBase` when the file has packed/plain8 records; keep
     `wo_a`/`indexer` behavior explicit (if no grouped `wo_a` kernel, draft
     `wo_a` remains unpacked bf16 or store it exact/bf16 in the draft file);
   - keep target behavior unchanged when the file has `layers.*` and `mtp.*`
     (target still skips `role: mtp` records).
3. **`FitqModelLoader`:** the current `load_unpacked` path explicitly raises
   when drafter records contain packed/plain8 matrices. A draft model whose
   `get_quant_method` returns FITQ methods now enters the normal `load_weights`
   path; verify:
   - `roles` gets `drafter=True` from `role: mtp`, `mine` filters drafter
     records, `shared` head/embedding are absent/aliased and not required;
   - `FitqLinearMethod`/`FitqMoEMethod` load local TP shards for draft layers
     (same TP=2 plan; draft weights are TP-sharded like target);
   - plain draft tensors (norms/router/confidence/Markov/headless params) go
     through the draft model's `load_weights` name mapping
     (`_remap_dspark_name`), and `context_wkv_proj` duplicates still work;
   - `absent` ignores target embed/head for drafter; no extra full-table read
     on the target side.
4. **Launcher/config:** document the draft `speculative_config` for a FITQ
   draft: `method: dspark`, `model: <draft-fitq-dir>`, `draft_load_config` /
   quantization resolution as above, `num_speculative_tokens: 5`; target
   stays `--quantization fitq --load-format fitq`. Add CPU tests that the
   draft config resolves to `fitq` and that the shim does not alter native
   non-FITQ draft behavior (`deepseek_v4_fp8` safetensors path unchanged).

### Gates before accepting a FITQ draft

- **CPU:** synthetic draft FITQ file unit tests for mapping/loader/config,
  byte accounting (expected ~1.6–1.7 GiB/card at t3+t4, ~0.3 GiB embed),
  indirection/role/PP guards; real draft/or target header parse only.
- **GPU (later):** draft loads on PP1 TP2 with no target
  parameter changes; `/health`, smoke, tool call; target-token parity vs
  baseline; same-prompt decode battery before/after: mean acceptance length
  (baseline smoke 2.67–4.82; TP2 break-even is >2.25 tokens/step), per-position
  acceptance rates, drafts/draft_tokens/accepted, **steps/s and tokens/s**
  (prompt-dependent acceptance), long-context needle/tool request; record
  memory/card and free memory vs the 4.4 GiB baseline.
- **Quality/KLD:** target weights are untouched, so target KLD/quality is
  unchanged; if desired, compare draft next-token logits on held-out text
  against the exact `mtp.*` source (draft-logit KL/acceptance proxy), not a
  target-KLD claim. Existing local harness lacks a DeepSeek native reference
  raw JSON for target KLD; keep the existing parity/decode/needle/tool-call
  gate and add the acceptance matrix. Reject any draft arm whose acceptance or
  real workload throughput loses the concurrency gain; keep DSpark enabled.
- **Public hygiene:** no weights, FITQ containers, calibration data or
  private paths in public commits; keep Apache-2.0 notices.

## GPU validation plan (CPU tests done)

1. Rebuild/install the plugin in an isolated scratch venv (existing approved
   procedure; not done here) and run boot smoke on TP2×PP2 `20,20`, 175 W,
   clock-pinned for timing, with FP8 KV/Engram SSD/DSpark; record per-card
   model load and free memory.
2. Expect PP0/PP1 load reduction: 0.308 GiB/card from int8row embedding on
   all four cards (PP0 target + PP1 embed replica), with decode battery,
   needle, tool-call and parity vs stage4 result unchanged (row values are
   bit-identical; verify GPU fp32/bf16 rounding on device and CUDA graph
   replay).
3. Measure KV pool blocks (expected ~+0.31 GiB/card on PP1, plus PP0 headroom)
   and confirm no new peak/transient/OOM; repeat with util sweep from
   a util sweep if desired.
4. `wo_a` packed t4: implement/integrate grouped op + attention hook on a
   follow-up branch; run layer parity vs current bf16 unpack, decode battery,
   clock/power-pinned prefill+decode A/B (watch the historical 30% prompt
   slowdown), then measure expected −0.469 GiB/card/stage. Keep default
   unpacked until all pass.
