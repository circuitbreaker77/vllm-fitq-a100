# Engram lookahead

A default-off, advisory page-cache prefetcher for DeepSeek-V4.1 Engram tables
that stay on the SSD (`vllm_fitq/engram_lookahead.py`). While the engine
computes one prefill chunk, a daemon thread computes the n-gram row ids of the
next chunks from the prompt token ids and asks the OS to pull those rows into
the page cache before the layer lookup reaches them. Nothing here feeds model
outputs: a wrong, late or missing prefetch only costs time, and any failure is
counted and switches the prefetcher off.

On the development cards, at a pinned SM clock, the TP2×PP2 recipe with the
prefetcher on passed its hard gates (10 of 10) against the same recipe with it
off: engine prefill time −16%, Engram fetch wall time −54%, decode step
unchanged.

## Knobs

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_ENGRAM_LOOKAHEAD` | `0` (off) | Chunks ahead to prefetch (1..16; larger values clamp with a warning). |
| `VLLM_ENGRAM_LOOKAHEAD_MODE` | `advise` | `advise`: `posix_fadvise(WILLNEED)` page-cache readahead; `read`: `pread` rows into a discarded buffer (falls back to `advise` where the syscall is unavailable). |
| `VLLM_ENGRAM_LOOKAHEAD_PIECE_TOKENS` | `1024` | Tokens per hash/prefetch piece (1..16384). |
| `VLLM_ENGRAM_LOOKAHEAD_MIN_TOKENS` | `256` | Skip requests with fewer uncomputed prefill tokens. |
| `VLLM_ENGRAM_LOOKAHEAD_MAX_QUEUE` | `64` | Bounded range queue; the oldest range is dropped when full. |
| `VLLM_ENGRAM_LOOKAHEAD_MAX_ERRORS` | `16` | Error-breaker threshold; the lookahead disables itself afterwards. |
| `VLLM_ENGRAM_LOOKAHEAD_MERGE_GAP_PAGES` | `0` | Merge page ranges separated by at most this many pages. |
| `VLLM_ENGRAM_CHAIN_L1_L14` | `0` | Explicit L1→L14 ordering inside each lookahead piece and chain-pair counters. Needs at least two ordered Engram layers; otherwise logged inactive. |
| `VLLM_ENGRAM_WARM_L1_SCALES` | `0` | Mark the layer-1 table for scale warm at open. |

## What runs

- **Lookahead.** The host `DeepseekV41ModelState` is wrapped at plugin install
  when `VLLM_ENGRAM_LOOKAHEAD > 0`: `add_request` registers the request's
  prompt token ids (copied to an int32 array) and `num_computed_tokens`,
  `remove_request` drops them, and `prepare_inputs` feeds each step's
  prefilling rows. A daemon thread computes the upcoming chunks' n-gram row
  ids with a NumPy twin of the host hash kernel and warms the local row pages
  of this rank's table in the OS page cache. It never touches the row cache,
  GPU buffers, streams or the model.
- **Exactness.** `build_lookahead` copies `token_map`, `multipliers`,
  `primes`, `offsets`, `pad_id` and the layout's layer ids from the model's
  `NgramHashState` and self-checks its NumPy hash against an independent
  scalar reference (image sentinel, sticky dead blocking and request-start
  padding included) before starting. The prefetch target maps global ids to
  local row ids with the same `[vocab_start, vocab_end)` window and head-column
  range as `EngramOnDisk.lookup`. A mismatch fails closed: one warning, no
  thread.
- **Prefix and lifecycle.** Ranges start at the later of
  `num_computed_tokens` (a prefix-cache hit at add time) and the current chunk
  end; tokens already computed are never prefetched. Aborts, preemptions, slot
  reuse and same-`req_id` re-adds cancel queued ranges; a rewound
  `num_computed_tokens` resumes from the new end; out-of-date pieces are
  skipped as stale; the last scheduled chunk drops the per-request state.
- **Chain.** The model already calls both Engram layers'
  `prepare_embeddings` before the decoder layers on one shared prefetch
  stream, so the L1→L14 order is structurally present without the flag. The
  chain flag orders each lookahead piece's targets L1 then L14 and counts
  chain pairs; it does not create a second stream.
- **L1 scale warm.** With `VLLM_ENGRAM_RESIDENT_SCALES=1` the local scale
  table is already read into host RAM at table open; the flag then only
  records `mode: resident_scales` with no extra I/O. With resident scales off
  it warms the layer-1 local scale range in the page cache at open. The record
  is written to each counter-log line as `scale_warm`; lookahead counters
  appear as `lookahead` / `lookahead_delta`, and the line also carries `layer`.

## Fallbacks

- Unset or `0` is inert: no patch, no thread, no log line.
- Invalid values log a warning once and stay off (a literal unexpanded
  `${...}` is rejected as non-integer).
- Changed host interfaces (`NewRequestData`, `InputBatch`,
  `DeepseekV41ModelState`) fail closed at install with a warning.
- Ranks without Engram tables (a later PP stage), non-SSD placement, a
  non-`int8row` table or bad hash parameters disable it with one warning; the
  engine is unaffected.
- Hook and thread failures are counted (`err`); the breaker switches the
  lookahead off after `VLLM_ENGRAM_LOOKAHEAD_MAX_ERRORS` errors.

## CPU tests

`tests/test_engram_lookahead.py` covers env parsing, the CPU hash against the
scalar reference (hand-computed values, dead and image sentinels, start
padding, sliced windows), page-range coalescing, the `advise`/`read` warmers,
the request window/prefix/abort/preempt/rewind/stale/drop/error paths, chain
ordering and fallback, scale-warm modes, counter-log fields, build off-cases
and the host-hook install and fail-closed contracts.
