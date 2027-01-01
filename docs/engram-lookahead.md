# Engram lookahead, L1->L14 chain and L1 scale warm

Default-off, advisory Engram prefill helpers in `vllm_fitq/engram_lookahead.py`.
Nothing here feeds model outputs: a wrong, late or missing prefetch only costs
time. The canonical production stack is unchanged unless an operator sets one
of these environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_ENGRAM_LOOKAHEAD` | `0` (off) | Chunks ahead to prefetch (1..16; larger values clamp with a warning). |
| `VLLM_ENGRAM_LOOKAHEAD_MODE` | `advise` | `advise`: `posix_fadvise(WILLNEED)` page-cache readahead; `read`: `pread` rows into a discarded buffer (falls back to `advise` where the syscall is unavailable). |
| `VLLM_ENGRAM_LOOKAHEAD_PIECE_TOKENS` | `1024` | Tokens per hash/prefetch piece (1..16384). |
| `VLLM_ENGRAM_LOOKAHEAD_MIN_TOKENS` | `256` | Skip requests with fewer uncomputed prefill tokens. |
| `VLLM_ENGRAM_LOOKAHEAD_MAX_QUEUE` | `64` | Bounded range queue; the oldest range is dropped when full. |
| `VLLM_ENGRAM_LOOKAHEAD_MAX_ERRORS` | `16` | Error-breaker threshold; the lookahead disables itself afterwards. |
| `VLLM_ENGRAM_LOOKAHEAD_MERGE_GAP_PAGES` | `0` | Merge page ranges separated by at most this many pages. |
| `VLLM_ENGRAM_CHAIN_L1_L14` | `0` | Explicit L1->L14 ordering inside each lookahead piece and chain-pair counters. Requires at least two ordered Engram layers; otherwise logged inactive. |
| `VLLM_ENGRAM_WARM_L1_SCALES` | `0` | Mark the layer-1 table for scale warm at open. |

## What runs

- **Lookahead.** The host `DeepseekV41ModelState` is wrapped at plugin install
  when `VLLM_ENGRAM_LOOKAHEAD > 0`: `add_request` registers the request's
  prompt token ids (copied to an int32 array) and `num_computed_tokens`;
  `remove_request` drops it; `prepare_inputs` feeds each step's prefilling
  rows. A daemon thread computes the upcoming chunks' n-gram row ids with a
  NumPy twin of the host hash kernel and warms the local row pages of this
  rank's table in the OS page cache. It never touches the row cache, GPU
  buffers, streams or the model.
- **Exactness.** `build_lookahead` copies `token_map`, `multipliers`, `primes`,
  `offsets`, `pad_id` and layout layer ids from the model's `NgramHashState`
  and self-checks its NumPy hash against an independent scalar reference
  (including the image sentinel, sticky dead blocking and request-start
  padding) before starting. The prefetch target maps global ids to local row
  ids with the same `[vocab_start, vocab_end)` window and head-column range as
  `EngramOnDisk.lookup`. A mismatch fails closed: warning once, no thread.
- **Prefix / lifecycle.** Ranges start at the later of
  `num_computed_tokens` (prefix-cache/KV-tier hit at add time) and the current
  chunk end; tokens already computed are never prefetched. Aborts, preemptions,
  slot reuse and same-`req_id` re-adds cancel queued ranges; a rewound
  `num_computed_tokens` resumes from the new end; out-of-date pieces are
  skipped as stale; the last scheduled chunk drops per-request state.
- **Chain.** On this stack the model already calls both Engram layers'
  `prepare_embeddings` before the decoder layers on one shared prefetch stream,
  so the L1->L14 chain is structurally present in the baseline. The chain flag
  orders each lookahead piece's targets L1 then L14 and counts chain pairs; it
  does not create a second stream.
- **L1 scale warm.** With `VLLM_ENGRAM_RESIDENT_SCALES=1` (canonical A1) the
  local scale table is already read into host RAM at table open; the flag
  records `mode: resident_scales` with no extra I/O (`scale_read_ns == 0` in
  the plan10 counter replay confirms scales are resident). With resident scales
  off, the flag warms the layer-1 local scale range in page cache at open. The
  record is written to each counter-log line as `scale_warm`; lookahead
  counters appear as `lookahead` / `lookahead_delta` and the line also carries
  `layer`.

## Fallbacks

- Unset/`0` env is inert: no patch, no thread, no log line.
- Invalid values log a warning once and stay off (a literal unexpanded
  `${...}` is rejected as non-integer).
- Changed host interfaces `NewRequestData`, `InputBatch` or
  `DeepseekV41ModelState` fail closed at install with a warning.
- Ranks without Engram tables (PP1), non-SSD placement, a non-`int8row` table
  or bad hash/geometry parameters disable with one warning; the engine is
  unaffected.
- Hook and thread failures are counted (`err`); the breaker switches the
  lookahead off after `VLLM_ENGRAM_LOOKAHEAD_MAX_ERRORS` errors.

## CPU tests

`tests/test_engram_lookahead.py` covers env parsing, the CPU hash against the
scalar reference (hand-computed values, dead/image sentinel, start padding,
sliced windows), page-range coalescing, `advise`/`read` warmers, the request
window/prefix/abort/preempt/rewind/stale/drop/error paths, chain ordering and
fallback, scale-warm modes, counter-log fields, build off-cases and host hook
install/fail-closed contracts. Added to `tests/run_cpu_tests.py`.
