# Kernel and runtime parity notes

The base plugin already supplies the FITQ kernels and runtime. This fork adds
the model formats and runtime pieces needed by DeepSeek-V4.1 FITQ models on
A100 (SM80) cards while keeping the implementation in the plugin. This page records
what is present, what is intentionally different, and what remains for GPU
validation.

## Coverage

| Area | Implementation | Status in this fork |
|---|---|---|
| FITQ 1.0 single container | `fitqfile.py` parser + `quant.py`/`loader.py` methods | base plugin |
| FITQ 2.0 | `fitqfile.py` parser + model adapters | base plugin |
| Variable-width ReLU² experts | `quant.py` `FitqMoEMethod` with `parts=1`, `relu2_tanh` and per-expert inner sizes | base plugin; covered by CPU tests |
| Dense and MoE tensor parallelism | `tp.py` shard planner/direct reader + TP paths in `quant.py` and `loader.py` | TP=1/2/4 with PP; synthetic and direct-format CPU tests, GPU parity pending |
| DeepSeek-V4.1 target `model.fitq` | container records, PP-stage-aware loader, role filter skips `mtp.*`; on-card `int8row` embedding (`FitqEmbeddingMethod`, local TP rows, uint8+fp16 scales) | added/verified with CPU tests; int8row embedding byte math and dev909 integration tested, GPU parity pending |
| DeepSeek-V4.1 Engram `int8row` tables | `engram.py` + `kernels/engram_rows.cpp`: SSD row cache or host-RAM placement, fixed staging; TP head-range row slices and aggregate cache budget | added; CPU-tested, GPU parity pending |
| DeepSeek-V4.1 vision / aligner | `vision.py` + `loader.py` + `tp_guards.py`: unquantized BF16 vLLM linears; TP-local `int8row`/`exact` slice decode (QKV/merged/column/row/replicated), `image_*` BF16→F32 cast, PP-stage/text-only skip; active vision TP=2/4 weights-mode guard; DSpark active-vision contract | added; CPU stub + real-dev909 linear tests, GPU gate pending (`docs/gpu-ds-vision-validation.md`) |
| DeepSeek-V4.1 SM80 FP8 MLA KV | 584-byte V4 records for SWA and compressed caches; V4 writer in `kernels/ds_kv.cu`; existing `v4_records` attention kernel; default-off `VLLM_FITQ_DS_V4_UNPACK` high-byte-PRMT + single-FMA codec and `VLLM_FITQ_DS_INDEXER_KREUSE` prefill G=8/decode G=1 dynamic Triton indexer | added; CPU tests, GPU validation gates staged |
| DeepSeek-V4.1 SM80 BF16 MLA KV | plain BF16 caches + correctness-first PyTorch sparse-MLA fallback (`ds_kv.py`) | added (fallback) |
| DeepSeek-V4.1 separate DSpark draft | `dspark.py` + `tp_guards.py` + `deepseek41.py` + `loader.py`: keeps draft quantization (native FP8 drafts re-resolve to `deepseek_v4_fp8`; separate FITQ 1.0 draft uses `fitq` + `mtp.*` mapping), sets the draft loader, classifies a separate FITQ draft by absence of decoder-layer records, explicit TP contract guards including relay-free PP partitions (e.g. 20,20); Recipe B artifact ~5.19 GiB | native draft added; separate FITQ draft implemented, CPU tests + GPU TP2×PP2 boot/memory/KV pass (PP1 53.85 GiB, 25,835 blocks); acceptance/parity/decode gates stopped before running |
| Linear / head / groups / MoE kernels | `kernels/{linear,small,large,input,experts}.cu` | base plugin |

## Tensor parallelism

The core accepts TP=1, 2 and 4, including TP together with pipeline-parallel
stages. It does not accept expert, data, sequence or context parallelism.
vLLM retains ownership of input splitting, output gathering and all-reduce;
the plugin returns local output shards or partial sums and does not add a
second reduction.

- Column-parallel dense layers shard every logical output separately before
  concatenating local fused outputs. Row-parallel layers shard input tiles and
  return partial sums. Replicated layers keep full weights. Repeated stored
  matrices remain deduplicated when their local plans are identical.
- Gate and up rows use the same intermediate bounds, including different gate
  and up output rotations. Down matrices use those bounds as input columns.
  SiLU, clamped SiLU, tanh-GELU and clamped ReLU² are elementwise, so each rank
  activates its local rows before the down-projection partial is reduced.
- Uneven expert widths use balanced contiguous chunks. Every ungated local
  output is 128-aligned, and different gate/up rotations always use a
  128-aligned boundary so one epilogue block cannot mix rotations. Other
  gated chunks are multiples of 64, the applicable input/output rotations and
  sign words, and 128 for FITQ 2.0 activation blocks. Every expert's actual
  gate/down plan is validated, not just the largest local width. The largest
  actual local width, not vLLM's nominal uniform partition width, sizes the
  expert kernel; shapes that cannot be partitioned this way are rejected.
- Packed 16x16 tiles, plain8 rows, exact matrices, row scales and packed sign
  words are read directly from the local file ranges and transformed on CPU
  before copying. TP loads do not prefetch complete records on every rank, and
  load-time performance is unmeasured. TP=1 keeps the original load path.
- FITQ 2.0's independent 128-input activation blocks retain their scaling
  semantics. FITQ 1.0 has one dynamic scale per activation row; each TP rank
  computes that scale over its local row; the SM80 MoE reference does the same
  for expert activations. TP=1 and TP>1 therefore need numeric comparison, not a bit-identity
  assumption.

Remaining adapter work and unsupported cases:

- DeepSeek-V4.1 `EngramOnDisk` now shards `int8row` tables by dev909 head
  ranges, with local SSD/RAM row slices and an aggregate per-table cache
  budget. Low-level lookup stays local; `Engram.embed` and the Ampere column
  gather perform gathering, including last-rank padding. The external Q6_K
  fallback is explicitly TP=1-only. For DSpark TP>1, `tp_guards.py` allows the
  separate-draft CPU contract (native safetensors or FITQ 1.0) when draft TP is
  1 or target TP, draft PP=1, and the target PP partition needs no cross-stage
  cache relay (for DeepSeek-V4.1, cuts at the shared-KV source boundary, e.g.
  `VLLM_PP_LAYER_PARTITION=20,20`; the default even split agrees). The last PP
  stage must start before the first DSpark target layer (strictly before layer
  37 here). A separate FITQ draft is classified by its file having no decoder
  layers; the target file keeps its layers and `mtp.*` records for
  in-checkpoint drafts. The native DSpark context-WKV projection is replicated
  (`disable_tp=True`) because every TP rank holds the same target hidden states
  and MLA KV caches; the native relay copy would likewise run per rank on
  replicated caches, but relay-crossing target PP partitions with TP>1 remain
  guarded until GPU validation. Default sequential Markov sampling uses the
  TP-gathered full-vocabulary logits and stays replicated; batch-sharded
  sampling with TP>1 remains rejected. When a pipeline stage starts at or
  after the last KV-source layer (for example the second stage of `20,20`),
  the plugin disables dev909's bounded SWA decoder replay so layers run on
  the full batch instead of an empty pre-replay range. In-checkpoint drafts,
  implicit FITQ or explicit non-safetensors loaders, unpacked FITQ draft
  loading, EP/DP/context/sequence parallelism are rejected.
  DeepSeek-V4.1 active vision/aligner is adapted for TP=2/4 when the
  flattened config has `vision_n_layers`/`vision_n_heads`, heads divide TP,
  and `--mm-encoder-tp-mode weights` is used; other vision models, data
  encoder mode and non-divisible heads remain rejected. `--language-model-only`
  and zero modality limits remain text-only exceptions when precomputed MM
  embeddings are disabled. The vision guard applies to the target model only:
  a drafter loaded from the same FITQ file (`runner_type="draft"`) is
  text-only and is not rejected for the target's vision records. Vision
  records are skipped without plain dequant on PP stages without the tower
  (and text-only loads); live tower records load local TP slices via
  `vision.py` (`image_*` cast to the wrapper's F32 params). These guards do
  not make the full multi-rank DeepSeek TP2xPP2 path GPU-validated;
  context-WKV, target aux capture over PP, DSpark TP MoE/all-reduce,
  shared-head logits, vision GPU execution, numerical parity, memory and
  performance validation remain pending.
- LM heads require an unpadded vocabulary with no added tokens. `FITQ_EDIT`
  rejects tensor-parallel layers rather than applying full-matrix offsets to a
  local shard. Other model-specific adapters are not covered by the core CPU
  tests.

## Opt vs kernel differences

The plugin and an earlier in-tree runtime use different kernel layouts and
launch structures. Both implement the same FITQ arithmetic and shapes, but the
following performance-only differences remain:

| Feature | Plugin | Notes |
|---|---|---|
| Small-M kT3 expert path | tiled expert kernel with 8/16/32/64/128-row tiles and `FITQK_FEW` threshold | No dedicated 8-row `kT3` specialization/selection like the in-tree runtime |
| Route + activation input quantization | separate route and `convert_input` launches | In-tree runtime fused route with the first Hadamard quant; not ported |
| Expert combine | vectorized `add_up` (4 bf16 outputs per thread) and split combine kernel | present |
| Variable-width ReLU² | `ExpertMat` per-expert inner size; `relu2_tanh` activation | present; CPU-tested method construction |
| Adaptive ReLU² thread count | fixed launch block sizing | in-tree runtime selected 1024 vs 256 threads by width; not ported |
| Row limit / workspace | `MAX_ROWS = 4096` Python split; internal allocations via PyTorch | In-tree runtime passed a shared workspace and supported a workspace row cap; plugin allocates per call (graph-aware) |
| Linear layers | one fused op per input-sharing matrix group; internal scratch | In-tree runtime used caller-provided scratch slices and workspace-size ops; not needed for plugin correctness |
| Eager dense linear dispatch | `FitqLinearMethod.apply` calls the raw `_fitqk.linear` op for eager calls; the `fitq::linear` custom op is kept for compile/tracing/fake and CUDA-graph capture | Removes the Python custom-op schema wrapper from eager dense layers without changing graph/compile behaviour |
| Dense large-batch block shape | `large_batch` gates 128 x 256 to K >= 2048 and output width >= 2048 with a 1.8 relative cost on 74-SM SM80 parts; otherwise prefers W=1 (64 x 128 / 128 x 128) | Keeps short-K and narrow linear layers from regressing on the wide shape; parity is covered by the same linear math |

These differences are performance items, not format or math changes. Before
switching the default serving path, run the L3 GPU parity and clock/power-pinned
A/B checks described in [testing.md](testing.md), and port an optimization only
with its own numeric parity and A/B evidence. New plugin-side kernels written
in this fork are clean implementations against the Apache-2.0 plugin sources
and FITQ specification, not copies of third-party kernel files.

## Known limitations

- Tensor parallelism is limited to the core cases and alignments in
  [Tensor parallelism](#tensor-parallelism). `int8row` Engram has CPU-tested TP
  row-range support; Q6_K and unpacked FITQ draft loading are TP=1-only.
  DSpark/vision/draft TP has explicit CPU guards, including the native
  separate-safetensors draft contract with relay-free target PP partitions
  (e.g. 20,20), and DeepSeek-V4.1 vision has CPU-tested TP2/4 local slice
  loading plus PP-stage skip, but no multi-rank GPU support claim.
  Relay-crossing PP partitions, other vision models, data-mode encoders and
  batch-sharded sampling stay TP-guarded.
  Padded/added-vocabulary heads and `FITQ_EDIT` still
  require adapter work or validation. Ungated 64-mod-128 local outputs and
  mixed-rotation boundaries below 128 are rejected. GPU model-level TP parity
  has not been run.
- DeepSeek-V4.1 SM80 FP8 KV uses the existing packed V4 attention kernel and
  a new record writer. The BF16 KV mode uses a correctness-first PyTorch
  fallback, not the packed CuTe kernel; the PP relay copies plain BF16 rows as
  1024-byte rows through the paged cache view. On Ampere, a missing new/changed
  upstream interface or an ineffective/partial patch makes shim installation
  raise instead of silently leaving stock MXFP8/NVFP4 KV records active;
  non-Ampere hosts keep the no-op return.
- DeepSeek-V4.1's indexer K cache remains the upstream SM80 MXFP4 cache; this
  is separate from the MLA value/KV cache. On unmodified vLLM the A100
  `AmpereSparseAttnIndexer` constructor temporarily treats DeepGEMM as
  available while constructing the unused stock indexer, then restores the
  guard; `forward_cuda` uses the SM80 indexer op.
- DeepSeek-V4.1 DSpark in-file `mtp.*` records are skipped for the target;
  using the separate draft directory is recommended for 64 GB cards.
- DeepSeek-V4.1 `embed.weight` `int8row` stays uint8+fp16 on the card when
  the file has that record (TP-local rows only); other embedding records use
  the existing dequantize-at-load path. `wo_a` is still unpacked to bf16:
  keeping packed t4 needs a grouped FITQ kernel plus an attention `_o_proj`
  hook; requirements and the 0.469 GiB/card/stage saving are in
  `docs/weight-memory.md` (default unchanged until GPU validated).
