# Tensor parallelism

The dense and MoE methods accept `--tensor-parallel-size` 1, 2 or 4, alone or
together with `--pipeline-parallel-size`. `tp.py` plans the shards and reads
the local tiles; `quant.py` and `loader.py` apply the plans. All of it is
covered by CPU tests on synthetic files. GPU parity against TP=1 has not been
run yet; the list is in [testing.md](testing.md#gpu-checks-l3).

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
