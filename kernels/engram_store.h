// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
//
// Host-side Engram row store: SSD row cache with set-associative LRU
// eviction, resident scale table, batch dedupe and a parallel pread worker
// pool.  Kept free of ATen/CUDA includes so a CPU host test can compile and
// exercise the exact cache/fetch logic.  kernels/engram_rows.cpp is the thin
// ATen/CUDA wrapper around this file.
//
// Design ideas for the row cache, resident scales, parallel fetch and batched
// dedupe follow open-source DeepSeek-V4.1 Engram implementations (Morrowmake's
// vllm-cmp170hx fork, adrienbrault's bounded SSD row store, domrockt's
// file-backed Engram hooks and antirez/ds4's sorted-dedup pread reader).  The
// code here is independent; no code was copied.
#pragma once

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fitqk {
namespace engram_host {

struct Config {
  int fetch_threads = 8;
  int cache_ways = 8;
  bool resident_scales = true;
};

// Counters returned by engram_stats, in this order.  The first four match
// the legacy engram_counters tensor.
struct Stats {
  int64_t hits = 0;
  int64_t misses = 0;
  int64_t reads = 0;  // logical row-cache misses (one per unique miss, not pread calls)
  int64_t slots = 0;  // usable cache slots after set-associative rounding
  int64_t rows_requested = 0;  // live (non-dead) row requests
  int64_t duplicate_hits = 0;  // duplicate row IDs served from this batch
  int64_t evictions = 0;
  int64_t pread_ops = 0;  // logical powreads (one per row part read)
  int64_t data_read_ns = 0;
  int64_t scale_read_ns = 0;
  int64_t fetch_wall_ns = 0;  // total host callback time, including planning/scatter
  int64_t lookup_calls = 0;
  int64_t cache_ways = 0;
  int64_t cache_sets = 0;
  int64_t resident_scales = 0;
  int64_t fetch_threads = 0;
};

constexpr int kStatsCount = 16;

struct Table {
  int fd = -1;
  int64_t data_base = 0;
  int64_t scale_base = 0;
  int64_t row_bytes = 0;
  int64_t total_rows = 0;
  size_t slots = 0;
  uint32_t ways = 1;
  uint32_t sets = 0;
  std::vector<uint8_t> cache_data;
  std::vector<uint16_t> cache_scales;
  std::vector<int64_t> slot_row;
  std::vector<uint8_t> slot_age;
  std::unordered_map<int64_t, size_t> cache_map;
  std::vector<uint16_t> resident_scales;
  Stats stats;
  Stats published;  // last completed lookup snapshot for non-blocking readers
  std::mutex mu;
  mutable std::mutex pub_mu;
};

inline void publish_stats(Table& t) {
  std::lock_guard<std::mutex> lock(t.pub_mu);
  t.published = t.stats;
}

inline int64_t ns_now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline bool pread_all(int fd, void* dst, size_t n, int64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  while (n > 0) {
    const ssize_t got = pread(fd, p, n, static_cast<off_t>(off));
    if (got > 0) {
      p += got;
      n -= static_cast<size_t>(got);
      off += got;
      continue;
    }
    if (got < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

inline void die(const char* what, int64_t row) {
  std::fprintf(stderr, "vllm-fitq: Engram row %lld: %s\n", static_cast<long long>(row), what);
  std::abort();
}

inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline size_t set_base_of(const Table& t, int64_t id) {
  const size_t set = t.sets > 1 ? static_cast<size_t>(mix64(static_cast<uint64_t>(id)) % t.sets) : 0;
  return set * t.ways;
}

// Refresh recency for a filled slot.  Ages stay unique among filled slots in
// one set (0 oldest .. k-1 newest), so scanning a set for the minimum age is
// enough to find the LRU victim.
inline void touch_slot(Table& t, size_t slot, size_t base) {
  const uint8_t old = t.slot_age[slot];
  size_t others = 0;
  for (size_t s = base; s < base + t.ways; ++s) {
    if (s == slot || t.slot_row[s] < 0) continue;
    if (t.slot_age[s] > old) --t.slot_age[s];
    ++others;
  }
  t.slot_age[slot] = static_cast<uint8_t>(others);
}

struct Choice {
  size_t slot = static_cast<size_t>(-1);
  int64_t victim_id = -1;
  uint8_t victim_age = 0;
  bool found = false;
};

// Prefer an empty way, then the least-recently-used way that is not a slot
// reserved earlier by the same batch lookup (those are still being filled).
inline Choice choose_slot(const Table& t, int64_t id, const std::unordered_set<size_t>& pending) {
  Choice c;
  const size_t base = set_base_of(t, id);
  for (size_t s = base; s < base + t.ways; ++s) {
    if (t.slot_row[s] < 0 && pending.find(s) == pending.end()) {
      c.slot = s;
      c.found = true;
      return c;
    }
  }
  for (size_t s = base; s < base + t.ways; ++s) {
    if (t.slot_row[s] < 0 || pending.find(s) != pending.end()) continue;
    if (!c.found || t.slot_age[s] < c.victim_age ||
        (t.slot_age[s] == c.victim_age && s < c.slot)) {
      c.slot = s;
      c.victim_id = t.slot_row[s];
      c.victim_age = t.slot_age[s];
      c.found = true;
    }
  }
  return c;
}

inline std::shared_ptr<Table> make_table(int fd, int64_t data_base, int64_t scale_base,
                                         int64_t row_bytes, int64_t total_rows,
                                         int64_t cache_bytes, const Config& cfg) {
  auto t = std::make_shared<Table>();
  t->fd = fd;
  t->data_base = data_base;
  t->scale_base = scale_base;
  t->row_bytes = row_bytes;
  t->total_rows = total_rows;
  t->stats.fetch_threads = cfg.fetch_threads;
  if (cache_bytes > 0) {
    const size_t entry = static_cast<size_t>(row_bytes) + 2;
    size_t requested = static_cast<size_t>(cache_bytes / static_cast<int64_t>(entry));
    if (requested > 0) {
      uint32_t ways = static_cast<uint32_t>(std::max(1, cfg.cache_ways));
      if (ways > requested) ways = static_cast<uint32_t>(requested);
      if (ways == 0) ways = 1;
      size_t sets = requested / ways;
      if (sets == 0) {
        sets = 1;
        ways = static_cast<uint32_t>(std::min<size_t>(requested, ways));
      }
      const size_t slots = sets * ways;
      if (slots > 0) {
        t->slots = slots;
        t->ways = ways;
        t->sets = static_cast<uint32_t>(sets);
        t->cache_data.resize(slots * static_cast<size_t>(row_bytes));
        t->cache_scales.resize(slots);
        t->slot_row.assign(slots, -1);
        t->slot_age.assign(slots, 0);
        t->cache_map.reserve(std::min<size_t>(slots, 1u << 20));
      }
    }
  }
  if (cfg.resident_scales && fd >= 0 && scale_base >= 0 &&
      total_rows <= (static_cast<int64_t>(1) << 30)) {
    const size_t bytes = static_cast<size_t>(total_rows) * sizeof(uint16_t);
    if (bytes <= (static_cast<size_t>(2) << 30)) {
      t->resident_scales.resize(static_cast<size_t>(total_rows));
      if (!pread_all(fd, t->resident_scales.data(), bytes, scale_base)) {
        throw std::runtime_error("cannot read Engram scales for resident table");
      }
    }
  }
  t->stats.slots = static_cast<int64_t>(t->slots);
  t->stats.cache_ways = static_cast<int64_t>(t->ways);
  t->stats.cache_sets = static_cast<int64_t>(t->sets);
  t->stats.resident_scales = t->resident_scales.empty() ? 0 : 1;
  return t;
}

class Pool {
 public:
  explicit Pool(int threads) : size_(threads) {
    threads_.reserve(static_cast<size_t>(threads));
    for (int i = 0; i < threads; ++i) {
      threads_.emplace_back([this] { work(); });
    }
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lock(m_);
      stop_ = true;
      start_.notify_all();
    }
    for (auto& thread : threads_) thread.join();
  }
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  void run(int workers, const std::function<void()>& job) {
    if (workers <= 0 || size_ <= 0) return;
    std::lock_guard<std::mutex> one(call_);
    std::unique_lock<std::mutex> lock(m_);
    job_ = &job;
    wanted_ = left_ = std::min(workers, size_);
    start_.notify_all();
    done_.wait(lock, [&] { return left_ == 0; });
    job_ = nullptr;
  }

 private:
  void work() {
    std::unique_lock<std::mutex> lock(m_);
    for (;;) {
      start_.wait(lock, [&] { return stop_ || wanted_ > 0; });
      if (stop_ && wanted_ == 0) return;
      --wanted_;
      const auto* job = job_;
      lock.unlock();
      (*job)();
      lock.lock();
      if (--left_ == 0) done_.notify_all();
    }
  }
  std::mutex call_, m_;
  std::condition_variable start_, done_;
  const std::function<void()>* job_ = nullptr;
  int size_ = 0, wanted_ = 0, left_ = 0;
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

inline void lookup_batch(Table& t, const int32_t* ids, int64_t n,
                         uint8_t* stage_data, uint16_t* stage_scales,
                         const uint8_t* ram_table, const uint16_t* ram_scales,
                         const Config& cfg, Pool* pool) {
  std::lock_guard<std::mutex> lock(t.mu);
  const int64_t wall_start = ns_now();
  t.stats.lookup_calls++;
  if (n <= 0) {
    t.stats.fetch_wall_ns += ns_now() - wall_start;
    publish_stats(t);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const int64_t id = ids[i];
    if (id < -1 || id >= t.total_rows) die("id is outside the table", id);
    if (id >= 0) t.stats.rows_requested++;
  }
  if (ram_table != nullptr) {
    for (int64_t i = 0; i < n; ++i) {
      const int64_t id = ids[i];
      uint8_t* data = stage_data + i * t.row_bytes;
      if (id < 0) {
        std::memset(data, 0, static_cast<size_t>(t.row_bytes));
        stage_scales[i] = 0;
      } else {
        std::memcpy(data, ram_table + id * t.row_bytes, static_cast<size_t>(t.row_bytes));
        stage_scales[i] = ram_scales[id];
      }
    }
    t.stats.fetch_wall_ns += ns_now() - wall_start;
    publish_stats(t);
    return;
  }

  struct Job {
    int64_t id;
    int64_t slot;       // >= 0: cache slot destination
    int64_t dst_index;  // >= 0: direct staging row destination
  };
  std::vector<int64_t> src(static_cast<size_t>(n), -2);
  std::vector<Job> jobs;
  jobs.reserve(static_cast<size_t>(std::min<int64_t>(n, 1 << 20)));
  std::unordered_map<int64_t, int64_t> batch_map;  // id -> cache slot (>=0) or -(first_index+1)
  batch_map.reserve(static_cast<size_t>(std::min<int64_t>(n, 1 << 20)));
  std::unordered_set<size_t> pending;
  if (t.slots > 0) pending.reserve(static_cast<size_t>(std::min<int64_t>(n, 1 << 20)));
  const bool resident = !t.resident_scales.empty();

  for (int64_t i = 0; i < n; ++i) {
    const int64_t id = ids[i];
    uint8_t* stage_row = stage_data + i * t.row_bytes;
    if (id < 0) {  // DEAD_ID from the hash: zero row, not a cache lookup
      std::memset(stage_row, 0, static_cast<size_t>(t.row_bytes));
      stage_scales[i] = 0;
      src[i] = -2;
      continue;
    }
    // Check the batch dedupe map before the cache map: a miss reserved
    // earlier in this same lookup is already in cache_map, but its row has
    // not been fetched yet, so copying the cache slot now would read stale
    // bytes.  Scatter after the fetch copies it for every occurrence.
    auto bit = batch_map.find(id);
    if (bit != batch_map.end()) {
      t.stats.hits++;
      t.stats.duplicate_hits++;
      const int64_t value = bit->second;
      if (value >= 0) {
        src[i] = value;
      } else {
        const int64_t first = -value - 1;
        src[i] = -(first + 3);
      }
      continue;
    }
    if (t.slots > 0) {
      auto it = t.cache_map.find(id);
      if (it != t.cache_map.end()) {
        const size_t slot = it->second;
        std::memcpy(stage_row, t.cache_data.data() + slot * static_cast<size_t>(t.row_bytes),
                    static_cast<size_t>(t.row_bytes));
        stage_scales[i] = t.cache_scales[slot];
        touch_slot(t, slot, (slot / t.ways) * t.ways);
        t.stats.hits++;
        src[i] = -2;
        continue;
      }
    }
    t.stats.misses++;
    t.stats.reads++;
    bool cached = false;
    if (t.slots > 0) {
      Choice c = choose_slot(t, id, pending);
      if (c.found) {
        const size_t slot = c.slot;
        if (c.victim_id >= 0) {
          auto vit = t.cache_map.find(c.victim_id);
          if (vit != t.cache_map.end() && vit->second == slot) t.cache_map.erase(vit);
          t.stats.evictions++;
        }
        size_t others = 0;
        const size_t base = (slot / t.ways) * t.ways;
        for (size_t s = base; s < base + t.ways; ++s) {
          if (s == slot || t.slot_row[s] < 0) continue;
          if (c.victim_id >= 0 && t.slot_age[s] > c.victim_age) --t.slot_age[s];
          ++others;
        }
        t.slot_row[slot] = id;
        t.slot_age[slot] = static_cast<uint8_t>(others);
        t.cache_map[id] = slot;
        pending.insert(slot);
        if (resident) t.cache_scales[slot] = t.resident_scales[static_cast<size_t>(id)];
        jobs.push_back(Job{id, static_cast<int64_t>(slot), -1});
        batch_map.emplace(id, static_cast<int64_t>(slot));
        src[i] = static_cast<int64_t>(slot);
        cached = true;
      }
    }
    if (!cached) {
      batch_map.emplace(id, -(i + 1));
      if (resident) stage_scales[i] = t.resident_scales[static_cast<size_t>(id)];
      jobs.push_back(Job{id, -1, i});
      src[i] = -(i + 3);
    }
  }

  if (!jobs.empty()) {
    // Sorted by row ID = sorted file offset; adjacent rows share 4 KiB pages,
    // so the sequential issue order improves page-cache locality.
    std::sort(jobs.begin(), jobs.end(),
              [](const Job& a, const Job& b) { return a.id < b.id; });
    std::atomic<size_t> next{0};
    std::atomic<int64_t> failed_row{-1};
    std::atomic<int> failed_err{0};
    std::atomic<int64_t> data_ns{0}, scale_ns{0}, pread_ops{0};
    constexpr size_t kJobBatch = 4;
    auto job = [&] {
      int64_t local_data = 0, local_scale = 0, local_ops = 0;
      for (;;) {
        if (failed_row.load(std::memory_order_relaxed) >= 0) break;
        const size_t begin = next.fetch_add(kJobBatch, std::memory_order_relaxed);
        if (begin >= jobs.size()) break;
        const size_t end = std::min(begin + kJobBatch, jobs.size());
        for (size_t j = begin; j < end; ++j) {
          if (failed_row.load(std::memory_order_relaxed) >= 0) break;
          const Job& jb = jobs[j];
          uint8_t* data_dst;
          uint16_t* scale_dst;
          if (jb.slot >= 0) {
            const size_t slot = static_cast<size_t>(jb.slot);
            data_dst = t.cache_data.data() + slot * static_cast<size_t>(t.row_bytes);
            scale_dst = &t.cache_scales[slot];
          } else {
            const size_t di = static_cast<size_t>(jb.dst_index);
            data_dst = stage_data + di * static_cast<size_t>(t.row_bytes);
            scale_dst = &stage_scales[di];
          }
          const int64_t t0 = ns_now();
          const bool data_ok =
              pread_all(t.fd, data_dst, static_cast<size_t>(t.row_bytes),
                        t.data_base + jb.id * t.row_bytes);
          if (!data_ok) {
            failed_err.store(errno, std::memory_order_relaxed);
            failed_row.store(jb.id, std::memory_order_relaxed);
            break;
          }
          const int64_t t1 = ns_now();
          local_data += t1 - t0;
          local_ops += 1;
          if (!resident) {
            const bool scale_ok = pread_all(t.fd, scale_dst, 2, t.scale_base + jb.id * 2);
            if (!scale_ok) {
              failed_err.store(errno, std::memory_order_relaxed);
              failed_row.store(jb.id, std::memory_order_relaxed);
              break;
            }
            const int64_t t2 = ns_now();
            local_scale += t2 - t1;
            local_ops += 1;
          }
        }
      }
      data_ns.fetch_add(local_data, std::memory_order_relaxed);
      scale_ns.fetch_add(local_scale, std::memory_order_relaxed);
      pread_ops.fetch_add(local_ops, std::memory_order_relaxed);
    };
    if (cfg.fetch_threads <= 1 || jobs.size() < 64 || pool == nullptr) {
      job();
    } else {
      const int workers = static_cast<int>(
          std::min<int64_t>(cfg.fetch_threads, static_cast<int64_t>(jobs.size())));
      pool->run(workers, job);
    }
    t.stats.data_read_ns += data_ns.load(std::memory_order_relaxed);
    t.stats.scale_read_ns += scale_ns.load(std::memory_order_relaxed);
    t.stats.pread_ops += pread_ops.load(std::memory_order_relaxed);
    const int64_t bad = failed_row.load(std::memory_order_relaxed);
    if (bad >= 0) {
      const int err = failed_err.load(std::memory_order_relaxed);
      die(err ? std::strerror(err) : "read failed", bad);
    }
  }

  // Scatter cached miss rows to every occurrence; direct misses already sit
  // in their first staging row and are copied to later duplicate slots.
  for (int64_t i = 0; i < n; ++i) {
    const int64_t s = src[i];
    if (s >= 0) {
      const size_t slot = static_cast<size_t>(s);
      std::memcpy(stage_data + i * t.row_bytes,
                  t.cache_data.data() + slot * static_cast<size_t>(t.row_bytes),
                  static_cast<size_t>(t.row_bytes));
      stage_scales[i] = t.cache_scales[slot];
    } else if (s <= -3) {
      const int64_t first = -s - 3;
      if (first != i) {
        std::memcpy(stage_data + i * t.row_bytes,
                    stage_data + first * t.row_bytes,
                    static_cast<size_t>(t.row_bytes));
        stage_scales[i] = stage_scales[first];
      }
    }
  }
  t.stats.fetch_wall_ns += ns_now() - wall_start;
  publish_stats(t);
}

inline Stats stats_of(Table& t) {
  // Never block a Python/logging reader behind an in-flight host fetch: if
  // the table lock is busy, return the last completed lookup snapshot.
  if (t.mu.try_lock()) {
    const Stats copy = t.stats;
    t.mu.unlock();
    return copy;
  }
  std::lock_guard<std::mutex> lock(t.pub_mu);
  return t.published;
}

}  // namespace engram_host
}  // namespace fitqk
