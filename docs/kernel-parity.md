# Kernel and runtime parity notes

The base plugin already supplies the FITQ kernels and runtime. This fork adds
the pieces needed to run the supported models on A100 (SM80) cards while
keeping the implementation in the plugin. This page records what is present,
what is intentionally different, and what remains for GPU validation.

## Coverage

| Area | Implementation | Status in this fork |
|---|---|---|
| FITQ 1.0 single container | `fitqfile.py` parser + `quant.py`/`loader.py` methods | base plugin |
| FITQ 2.0 | `fitqfile.py` parser + model adapters | base plugin |
| Variable-width ReLU² experts | `quant.py` `FitqMoEMethod` with `parts=1`, `relu2_tanh` and per-expert inner sizes | base plugin; covered by CPU tests |
| Dense and MoE tensor parallelism | `tp.py` shard planner/direct reader + TP paths in `quant.py` and `loader.py` | TP=1/2/4 with PP; synthetic and direct-format CPU tests, GPU parity pending |
| On-card `int8row` embedding | `quant.py` `FitqEmbeddingMethod`: local TP rows as uint8 + fp16 scales | added; CPU tests, GPU parity pending |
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

- LM heads require an unpadded vocabulary with no added tokens. `FITQ_EDIT`
  rejects tensor-parallel layers rather than applying full-matrix offsets to a
  local shard. Other model-specific adapters are not covered by the core CPU
  tests.

## Opt vs kernel differences

The plugin and our previous in-tree runtime use different kernel layouts and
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
  [Tensor parallelism](#tensor-parallelism). In particular, padded or
  added-vocabulary heads and `FITQ_EDIT` still require adapter work; GPU
  model-level TP parity has not been run.
- FITQ 2.0: activation blocks of 128 inputs only (the format's standard), no
  files that need extra features (`required_features`), no partial or trimmed
  files.
