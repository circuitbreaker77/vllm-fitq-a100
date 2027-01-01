# Engram prefill: counters, parallel fetch, prefetch and cache policy

This page documents the CPU-implemented Engram prefill fixes and the GPU
validation plan. Nothing on this page has been GPU-validated yet.

## What changed

1. **Counters and timing.** `engram_counters` still returns the legacy four
   values `[hits, misses, reads, slots]`. A new `engram_stats` op returns 16
   values: the first four plus `rows_requested`, `duplicate_hits`, `evictions`,
   `pread_ops`, `data_read_ns`, `scale_read_ns`, `fetch_wall_ns`,
   `lookup_calls`, `cache_ways`, `cache_sets`, `resident_scales` and
   `fetch_threads`. Python exposes `FitqInt8RowTable.stats()` as a dict
   (falling back to the four counters if only the old op exists). Reading stats
   never blocks behind an in-flight host fetch: if the table lock is busy it
   returns the last completed snapshot.
   - `VLLM_ENGRAM_COUNTER_LOG=<path>` appends one JSONL record per lookup with
     table name, rank-local `row_start`, rows, cumulative `hits`/`misses`/
     `reads`/`slots`, hit rate, Python enqueue/decode `lookup_ms`, and the
     delta of all stats fields. Without a path, the Python logger reports an
     `ENGRAM_COUNTERS` line every 30 s (`VLLM_ENGRAM_COUNTER_LOG_INTERVAL`
     overrides the interval; 0 disables periodic logging).
   - `lookup_ms` is the Python-side enqueue and decode-launch time. The host
     callback runs asynchronously on the CUDA stream, so host fetch time is the
     C++ `delta.fetch_wall_ns` (reported once the callback completes, usually
     on the next log line).
2. **Parallel, coalesced row fetch.** `kernels/engram_store.h` replaces the
   serial callback loop:
   - row IDs are validated, duplicates are served from an in-batch map (counted
     as `hits` and `duplicate_hits`), and unique misses are sorted by row ID
     (file offset order, improving 4 KiB page-cache locality);
   - misses are read by a bounded persistent worker pool
     (`VLLM_ENGRAM_FETCH_THREADS`, default 8, 1 = old serial path) using
     `pread` and up to 8 reads in flight; the pool is per process and shared by
     both Engram tables, so it does not oversubscribe the host;
   - cached misses write directly into their cache slots; excess misses that
     cannot reserve a slot in the same batch (because all ways of their set are
     reserved by earlier misses in this batch) read directly into the first
     staging row and are copied to duplicates after the join, so one batch can
     never corrupt a slot that is still being filled;
   - read errors still abort the process rather than returning a wrong row.
3. **Prefetch side stream.** `EngramOnDisk.cpu_offload` is now resolved from
   `VLLM_ENGRAM_PREFETCH` with automatic default: enabled when CUDA is
   available, disabled on CPU tests. On a real host this makes upstream
   `Engram.prepare_embeddings` enqueue each layer's lookup on the prefetch
   stream (`vllm`'s shared Engram prefetch stream when
   `engram_config.cpu_offload` is true, otherwise one per Engram instance) and
   wait only at that layer. Fixed staging buffers and the stream host callback
   are unchanged, so the lookup remains CUDA-graph safe; the prefetch stream
   wait is recorded as an event dependency. `VLLM_ENGRAM_PREFETCH=0` restores
   inline main-stream execution for fallback/A-B.
4. **Cache policy.** The row cache is set-associative LRU
   (`VLLM_ENGRAM_CACHE_WAYS`, default 8, 1 = direct mapped) with one byte of
   recency metadata per slot (`slot_age`), instead of the FIFO ring. The local
   scale table is loaded into host RAM once at open
   (`VLLM_ENGRAM_RESIDENT_SCALES`, default on, 0 = read scales from disk), so
   a miss does one data read instead of two. Set-associative rounding can
   reduce usable slots by at most `ways - 1`; the reported `slots` counter is
   the usable count.
5. **DeepSeek row-cache default.** `VLLM_ENGRAM_ROW_CACHE_GIB` keeps the
   generic plugin default of 14 GiB. For DeepSeek-V4.1 the adapter default is
   **24 GiB/layer** when the variable is unset (the Mooncake-resident-safe
   first rung from the 121.5 GiB host budget). An explicit env value always
   wins; setting 14 explicitly keeps that value.

## Host memory budget with the new cache metadata

`VLLM_ENGRAM_ROW_CACHE_GIB` is an aggregate per-table budget across TP ranks.
Per slot the cache stores 258 B data+scale, 8 B `slot_row`, ~40.5 B worst-case
`unordered_map` node and 1 B `slot_age`: 307.5 B per 258 B nominal = ~1.192x
(the old cache was ~1.188x without `slot_age`; the empty-map case is ~1.035x).
The resident scale table adds 1.43 GiB total for both DeepSeek tables (about
0.72 GiB per PP0 rank) and staging ~0.03 GiB.

| `VLLM_ENGRAM_ROW_CACHE_GIB` (per layer) | Nominal total (2 layers) | Cache actual (map empty -> full) | + resident scales | Predicted `MemAvailable` with Mooncake loaded (~18.5 GiB) |
|---:|---:|---:|---:|---:|
| 14 | 28 GiB | 28.9 -> 33.4 GiB | ~34.8 GiB | ~55 GiB |
| **24 (DeepSeek default)** | 48 GiB | 49.5 -> 57.2 GiB | **~58.6 GiB** | **~30-31 GiB** |
| 28 | 56 GiB | 57.7 -> 66.8 GiB | ~68.2 GiB | ~20 GiB |
| 32 (not default) | 64 GiB | 66.0 -> 76.3 GiB | ~77.7 GiB | ~11-12 GiB, tight |

The 24 GiB/layer default keeps roughly 30 GiB spare with a loaded Mooncake
owner; measure the actual `MemAvailable`, `SwapFree` and Mooncake owner RSS on
the target host before using it in a serve script. Use
`VLLM_ENGRAM_RESIDENT_SCALES=0` if another ~1.4 GiB is needed.

## Lookahead, chain and L1 scale warm

See [engram-lookahead.md](engram-lookahead.md) for the default-off
`VLLM_ENGRAM_LOOKAHEAD`, `VLLM_ENGRAM_CHAIN_L1_L14` and
`VLLM_ENGRAM_WARM_L1_SCALES` switches, their CPU tests and fallbacks.

## CPU gates

- `python tests/run_cpu_tests.py -v` (with the usual vLLM/torch environment;
  `CUDA_VISIBLE_DEVICES=""`).
- `tests/test_engram_kernel_host.py` compiles and runs
  `tests/engram_store_test.cpp` with a normal C++20 compiler (no ATen/CUDA),
  covering LRU eviction order, batch dedupe and direct fallback, parallel
  reads, resident vs non-resident scales, RAM path, dead rows and stats.
- Real dev909 CPU contract tests via `tests/run_dev909_real_vllm.sh`
  (existing vLLM environment on a remote host, no install, no GPU).

## GPU validation plan (not run)

Use an isolated test environment, never a shared serving environment. Stop
any test server before rebuilding or changing env. Do not disturb a running
Mooncake service; record its owner RSS and segment state before each boot.
Use one GPU host at a time, pin `sudo -n nvidia-smi -lgc 1410,1410` for timing
arms and record the 175 W power limit with every result. Each probe is
individually runnable, fast to slow, with a short poll wait instead of blind
sleeps.

### Preflight (one boot)

1. Build `_fitqk.so` in the test venv with `kernels/build.py`; record its
   SHA-256. Verify `engram_stats` and `engram_counters` are registered.
2. Record `/proc/meminfo` (`MemTotal`, `MemAvailable`, `SwapFree`), cgroup
   `MEM_LIMIT`, Mooncake master `/metrics/summary` and owner `VmRSS`/`RssAnon`.
3. Boot with `VLLM_ENGRAM_PLACEMENT=ssd`, `VLLM_ENGRAM_PREFETCH=1`,
   `VLLM_ENGRAM_COUNTER_LOG=<rundir>/engram-counters.jsonl`, explicit
   `VLLM_ENGRAM_ROW_CACHE_GIB` per arm, 175 W, clocks pinned 1410 MHz, same
   TP2xPP2 `20,20` serve flags. Gate: `/health` 200, zero OOM/ERROR/Traceback,
   `SwapFree` drop <= 0.5 GiB, predicted `MemAvailable` >= 20 GiB for 24,
   `MemAvailable` never below 10 GiB (abort guard for any 32 arm).
4. After first lookup verify `slots` sums in the counter log match
   `floor(cache_bytes / 258)` rounded to sets*ways per table/rank, `cache_sets`
   and `cache_ways` match env, `resident_scales=1` unless disabled.

### Arm matrix

| Arm | Env / change | What it isolates | Expected / gate |
|---|---|---|---|
| A0 | previous plugin release, `G=14`, FIFO/serial/no prefetch (existing replay evidence) | baseline timings; only if a same-boot control is needed | old cold/warm chunk times and ~632 s prefill tax reference |
| A1 | new plugin, `G=14`, prefetch=1, threads=8, ways=8, resident=1 | full fix at the old cache size; check correctness first | counters logged; `reads=misses`, `pread_ops>=misses`, `delta_fetch_ms` shows parallel speedup; parity/needle pass |
| A2 | `G=24` (unset default check and explicit 24) | DeepSeek 24 GiB/layer default and memory margin | `slots` ~1.51x A1; hits rise, misses fall ~13% uniform; `MemAvailable` ~30 GiB, no swap/OOM; parity |
| B1 | A2 with `VLLM_ENGRAM_PREFETCH=0` | side-stream overlap A/B (both layers/early gather) | cold 4K/25K/120K TTFT and per-layer stall drop with prefetch=1; CUDA graph replay decode still exact |
| B2 | A2 with `VLLM_ENGRAM_PREFETCH=1` and `VLLM_ENGRAM_FETCH_THREADS` 1 vs 4 vs 8 | parallel fetch A/B (isolate SSD latency) | cold chunk ms/token falls with threads; `data_read_ns`/`fetch_wall_ns` drop; output bit-identical to threads=1 |
| B3 | A2 resident scales 1 vs 0 | one pread per miss (scale memory ~+1.4 GiB) | `pread_ops` per miss 1 vs 2, `scale_read_ns=0` vs >0; hit rate unchanged; memory delta matches |
| B4 | A2 cache ways 8 (LRU) vs 1 (direct mapped) | cache policy/hit-rate A/B | repeated n-gram / 25K warm prompt hit rate; no correctness change |
| C1 | arm B1/B2 winner, probes below | end-to-end natural-text cold/warm and mixed decode | see probes; no OOM/EDAC errors, 0 server errors, parity 32/32 + needle/tool battery PASS |

Run A1/A2 first (correctness + counters), then B arms one variable at a time
on the same prompts, then C1. Stop the server, confirm GPUs 0 MiB,
`nvidia-smi -rgc` between boots.

### Probes (each re-runnable alone)

1. **Counter contract probe (~10 s):** one 512-token prompt and one 4K prompt
   with `VLLM_ENGRAM_COUNTER_LOG` on; assert per layer `hits+misses ==
   rows_requested` (modulo async lag), `delta.duplicate_hits` present,
   `slots/cache_ways/resident_scales/fetch_threads` match config, and
   `delta.fetch_wall_ns` > 0. Confirm `lookup_ms` and fetch time are separate.
2. **Cold vs warm 4K/25K (~60-120 s):** fresh natural-text prompts at 4K and
   25K with distinct first tokens to force prefill; re-run the 25K prompt with
   a changed first token so rows are warm. Record TTFT, chunk ms/token, counter
   deltas, `delta.fetch_ms`, `delta.data_read_ms`, `iostat` rMB/s and
   MemAvailable. Gate: cold misses > warm misses; outputs deterministic.
3. **120K natural prompt (~3-6 min):** one long prompt for cache coverage /
   context scaling and memory; record per-chunk counters and no swap trend.
4. **Mixed prefill+decode (~90 s):** 25K prompt with two short 64-token streams
   staggered during prefill; check decode starvation and prefetch overlap.
5. **CUDA graph / capture check (~60 s):** run decode capture sizes used by
   the server with `VLLM_ENGRAM_PREFETCH=1` and 0; verify no capture error, no
   illegal memory access, and bit-identical token output for a fixed greedy
   prompt. If capture fails with prefetch=1, fall back to 0 and report.
6. **Parity/quality/needle (~10 min):** existing 32/32 greedy parity battery,
   decode battery 64, needle/tool checks, zero server errors, clean stop.
   Compare logprobs/outputs against A0; expected exact or within existing
   bf16 tolerance. Memory checks: `MemAvailable`, `SwapFree`, dmesg EDAC/OOM
   lines, GPUs 0 MiB after stop.

### Decision rules

- If `delta.fetch_ms` per chunk falls several-fold at the same `G` and cold
  TTFT drops, the parallel fetch is working; if not, check `pread_ops` vs
  misses and OS page-cache (`iostat`) before changing cache size.
- If `G=24` lowers misses ~13% and `MemAvailable` stays ~30 GiB with Mooncake
  loaded, adopt 24 as the DeepSeek serve default; do not push to 32 without
  stopping/emptying the Mooncake owner.
- If prefetch=1 lowers only the layer-14 wait and keeps decode outputs exact,
  keep it default; if CUDA graph replay is not exact, keep the env switch and
  report the failure before any live change.
- If hit rate is already high and slow chunks persist with counters showing
  low misses, the remaining gap is compute/indexer/host rather than Engram.
