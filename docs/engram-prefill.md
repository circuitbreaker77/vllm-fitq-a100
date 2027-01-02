# Engram row cache, counters and prefetch

How the DeepSeek-V4.1 n-gram (Engram) tables are read when they stay on the
SSD, and the knobs that control it. Placement is described in
[running.md](running.md#deepseek-v41-flash-1214-on-several-cards); the
default-off page-cache prefetcher has its own page,
[engram-lookahead.md](engram-lookahead.md).

## What the lookup does

1. **Counters and timing.** `engram_counters` returns the legacy four values
   `[hits, misses, reads, slots]`. `engram_stats` returns 16: those four plus
   `rows_requested`, `duplicate_hits`, `evictions`, `pread_ops`,
   `data_read_ns`, `scale_read_ns`, `fetch_wall_ns`, `lookup_calls`,
   `cache_ways`, `cache_sets`, `resident_scales` and `fetch_threads`. Python
   exposes `FitqInt8RowTable.stats()` as a dict. Reading stats never blocks
   behind an in-flight fetch: if the table lock is busy it returns the last
   completed snapshot.
   - `VLLM_ENGRAM_COUNTER_LOG=<path>` appends one JSONL record per lookup with
     the table name, the rank-local `row_start`, rows, cumulative counters,
     hit rate, Python-side `lookup_ms` and the delta of every stats field.
     Without a path the logger reports an `ENGRAM_COUNTERS` line every
     `VLLM_ENGRAM_COUNTER_LOG_INTERVAL` seconds (default 30; 0 disables it).
   - `lookup_ms` is the Python enqueue and decode-launch time. The host
     callback runs asynchronously on the CUDA stream, so host fetch time is
     `delta.fetch_wall_ns`, reported once the callback completes.
2. **Parallel, coalesced row fetch** (`kernels/engram_store.h`). Row ids are
   validated, duplicates are served from an in-batch map (`duplicate_hits`),
   and unique misses are sorted by row id so the reads walk the file forwards.
   Misses are read by a bounded worker pool (`VLLM_ENGRAM_FETCH_THREADS`,
   default 8; 1 is the serial path) with `pread`. Cached misses write straight
   into their slot; misses that cannot reserve a slot in the same batch read
   into the first staging row and are copied to the duplicates after the join,
   so a batch can never corrupt a slot that is still being filled. A read error
   aborts the process rather than returning a wrong row.
3. **Prefetch side stream.** With `VLLM_ENGRAM_PREFETCH=1` (the default when
   CUDA is available) vLLM's `Engram.prepare_embeddings` enqueues each layer's
   lookup on its prefetch stream and waits only at that layer, so both Engram
   layers overlap their host fetch with decoder compute. The fixed staging
   buffers and the stream host callback are unchanged, so the lookup stays
   CUDA-graph safe. `VLLM_ENGRAM_PREFETCH=0` runs it inline on the main
   stream.
4. **Cache policy.** The row cache is set-associative LRU
   (`VLLM_ENGRAM_CACHE_WAYS`, default 8; 1 is direct-mapped) with one byte of
   recency per slot. The local scale table is read into host RAM once at open
   (`VLLM_ENGRAM_RESIDENT_SCALES=1`, the default; 0 reads scales from disk),
   so a miss costs one read instead of two. Set-associative rounding can
   reduce the usable slots by at most `ways - 1`; the `slots` counter is the
   usable count.
5. **Cache size.** `VLLM_ENGRAM_ROW_CACHE_GIB` is an aggregate per-table
   budget across TP ranks, split pro rata by local rows; the default is
   14 GiB and 0 disables the cache.

Each slot holds `row_bytes + 2` bytes of data and scale plus about 50 bytes of
map and age metadata; the resident scale table is 2 bytes per row.

## Credits

The row-cache, resident-scale, parallel-fetch and dedupe design follows ideas
from Morrowmake's vllm-cmp170hx fork, adrienbrault's SSD row store, domrockt's
file-backed Engram hooks and antirez/ds4's sorted-dedup reader. The
implementation here is independent. The prefetch side stream is vLLM's Engram
prefetch stream (Apache-2.0); see [NOTICE](../NOTICE).

## CPU gates

- `python tests/run_cpu_tests.py -v`
- `tests/test_engram_kernel_host.py` compiles and runs
  `tests/engram_store_test.cpp` with a plain C++20 compiler (no ATen or CUDA):
  LRU eviction order, batch dedupe and the direct fallback, parallel reads,
  resident versus non-resident scales, the RAM path, dead rows and stats.
