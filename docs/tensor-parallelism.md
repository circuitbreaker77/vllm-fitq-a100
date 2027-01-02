# Tensor parallelism

The dense and MoE methods accept `--tensor-parallel-size` 1, 2 or 4, alone or
together with `--pipeline-parallel-size`. `tp.py` plans the shards and reads
the local tiles; `quant.py` and `loader.py` apply the plans. All of it is
covered by CPU tests on synthetic files. The TP2×PP2 DeepSeek-V4.1 recipe
(`VLLM_PP_LAYER_PARTITION=20,20`) passes a 32-prompt greedy-parity gate against
the recorded TP2×PP2 stage4 baseline on plugin `b6bc586`; the per-shard numeric
comparison against TP=1 listed in [testing.md](testing.md#gpu-checks-l3) is
still open.

## Who does what

vLLM owns input splitting, output gathering and the all-reduce. The plugin
returns local output shards or partial sums and does not add a second
reduction.

- Column-parallel dense layers shard every logical output separately before
  concatenating the local fused outputs. Row-parallel layers shard input tiles
  and return partial sums. Replicated layers keep full weights. Repeated
  stored matrices stay deduplicated when their local plans are identical.
- MoE layers shard the inner size. Gate and up rows use the same intermediate
  bounds, including different gate and up output rotations; down matrices use
  those bounds as input columns. SiLU, clamped SiLU, tanh-GELU and clamped
  ReLU² are elementwise, so each rank activates its local rows before the
  down-projection partial is reduced.
- Uneven expert widths use balanced contiguous chunks. Every ungated local
  output is 128-aligned, and different gate/up rotations always use a
  128-aligned boundary so one epilogue block cannot mix rotations. Other gated
  chunks are multiples of 64, of the applicable input/output rotations and sign
  words, and of 128 for FITQ 2.0 activation blocks. Every expert's actual
  gate/down plan is validated, not just the largest local width. The largest
  actual local width, not vLLM's nominal uniform partition width, sizes the
  expert kernel; shapes that cannot be partitioned this way are rejected.
- Packed 16x16 tiles, plain8 rows, exact matrices, row scales and packed sign
  words are read directly from the local file ranges and transformed on CPU
  before copying. TP loads do not prefetch whole records on every rank, and
  load-time performance is unmeasured. TP=1 keeps the original load path.
- FITQ 2.0's independent 128-input activation blocks keep their scaling
  semantics. FITQ 1.0 has one dynamic scale per activation row; each TP rank
  computes that scale over its local row, as the expert kernels do for expert
  activations. TP=1 and TP>1 therefore need numeric comparison, not a
  bit-identity assumption.

## Rejected up front

- Expert, data, sequence and context parallelism, alone or combined with TP.
- LM heads with a padded vocabulary or added tokens.
- `FITQ_EDIT` on a tensor-parallel layer: it would apply full-matrix offsets
  to a local shard.
- Merged outputs with `padding_size`.

Other model-specific adapters are not covered by the core tests.

The pipeline-boundary and partition rules in `tp_guards.py` follow vLLM's
`get_pp_indices` and `get_pipeline_boundaries` (Apache-2.0); see [NOTICE](../NOTICE).

## DeepSeek-V4.1 adapters

`tp_guards.py` holds the accept-or-reject rules for the DeepSeek-V4.1 adapters.
They run before any full weight is read. They are CPU checks; the recipe above
is the only multi-rank GPU evidence.

- **Engram tables.** `int8row` tables shard by hash-head range: each TP rank
  reads only its own heads and row range, `Engram.embed` and the Ampere column
  gather do the gathering, and the row-cache budget is aggregate across ranks.
  The external Q6_K GGUF fallback is TP=1-only.
- **Separate DSpark draft.** Accepted with TP>1 when the draft is a separate
  directory (native safetensors or FITQ 1.0), draft TP is 1 or the target TP,
  draft PP is 1, and the target PP partition needs no cross-stage cache relay
  (for DeepSeek-V4.1, `VLLM_PP_LAYER_PARTITION=20,20`; the default even split
  is the same). The last stage must start before the first DSpark input layer,
  37. In-checkpoint drafts, unpacked FITQ drafts and batch-sharded sampling
  are rejected with TP>1; FITQ drafts at TP=4 are also rejected at config time
  (use draft TP=1 or TP=2). When a stage starts at or after the last KV-source
  layer (the second stage of `20,20`), the plugin turns vLLM's bounded SWA
  decoder replay off for that stage so its layers run on the full batch.
- **Vision.** The tower and aligner load as local TP slices when the flattened
  config has `vision_n_layers`/`vision_n_heads`, heads divide TP (2 or 4) and
  `--mm-encoder-tp-mode weights` is used; other vision models, the `data`
  encoder mode and non-divisible heads are rejected. Later PP stages and
  text-only launches skip the vision records without reading them.
