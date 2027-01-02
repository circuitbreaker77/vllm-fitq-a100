// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
//
// Host-only CPU contract test for kernels/engram_store.h: compile with a
// normal C++20 compiler (no ATen/CUDA) and run.  Exercises row-cache LRU
// eviction, batch dedupe, parallel preads, resident scales, direct fallback
// and the host-visible stats.
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engram_store.h"

using namespace fitqk::engram_host;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

struct Fixture {
  std::string path;
  int fd = -1;
  int64_t rows = 0, row_bytes = 0, scale_base = 0;
  std::vector<uint8_t> data;
  std::vector<uint16_t> scales;

  Fixture(int64_t n, int64_t width) : rows(n), row_bytes(width), data(n * width), scales(n) {
    for (int64_t id = 0; id < rows; ++id) {
      for (int64_t j = 0; j < row_bytes; ++j) {
        data[id * row_bytes + j] = static_cast<uint8_t>((id * 37 + j * 11 + 5) & 0xff);
      }
      scales[id] = static_cast<uint16_t>((id * 131 + 7) & 0xffff);
    }
    char tmpl[] = "/tmp/fitq-engram-store-XXXXXX";
    const int tmp = mkstemp(tmpl);
    if (tmp < 0) {
      std::perror("mkstemp");
      std::exit(2);
    }
    path = tmpl;
    close(tmp);
    fd = open(path.c_str(), O_RDWR);
    if (fd < 0) {
      std::perror("open");
      std::exit(2);
    }
    auto write_all = [&](const void* src, size_t nbytes, int64_t off) {
      const auto* p = static_cast<const uint8_t*>(src);
      while (nbytes > 0) {
        const ssize_t got = pwrite(fd, p, nbytes, static_cast<off_t>(off));
        if (got <= 0) {
          std::perror("pwrite");
          std::exit(2);
        }
        p += got;
        nbytes -= static_cast<size_t>(got);
        off += got;
      }
    };
    write_all(data.data(), data.size(), 0);
    scale_base = static_cast<int64_t>(data.size()) + 64;
    write_all(scales.data(), scales.size() * sizeof(uint16_t), scale_base);
  }
  ~Fixture() {
    if (fd >= 0) close(fd);
    if (!path.empty()) unlink(path.c_str());
  }
};

void check_row(const Fixture& f, int64_t id, const std::vector<uint8_t>& stage_data,
               const std::vector<uint16_t>& stage_scales, int64_t index, int64_t row_bytes) {
  const uint8_t* row = stage_data.data() + index * row_bytes;
  if (id < 0) {
    for (int64_t j = 0; j < row_bytes; ++j) {
      if (row[j] != 0) {
        std::fprintf(stderr, "dead row at index %lld not zero\n", static_cast<long long>(index));
        ++g_failures;
        break;
      }
    }
    if (stage_scales[static_cast<size_t>(index)] != 0) {
      std::fprintf(stderr, "dead scale at index %lld not zero\n", static_cast<long long>(index));
      ++g_failures;
    }
    return;
  }
  if (std::memcmp(row, f.data.data() + id * row_bytes, static_cast<size_t>(row_bytes)) != 0) {
    std::fprintf(stderr, "data mismatch for row %lld at index %lld\n",
                 static_cast<long long>(id), static_cast<long long>(index));
    ++g_failures;
  }
  if (stage_scales[static_cast<size_t>(index)] != f.scales[static_cast<size_t>(id)]) {
    std::fprintf(stderr, "scale mismatch for row %lld at index %lld\n",
                 static_cast<long long>(id), static_cast<long long>(index));
    ++g_failures;
  }
}

int64_t cache_bytes_for_slots(int64_t slots, int64_t row_bytes) {
  return slots * (row_bytes + 2);
}

void lookup(Table& t, const std::vector<int32_t>& ids, std::vector<uint8_t>& stage_data,
            std::vector<uint16_t>& stage_scales, const Config& cfg, Pool* pool) {
  const int64_t width = t.row_bytes;
  stage_data.assign(ids.size() * static_cast<size_t>(width), 0);
  stage_scales.assign(ids.size(), 0);
  lookup_batch(t, ids.data(), static_cast<int64_t>(ids.size()), stage_data.data(),
               stage_scales.data(), nullptr, nullptr, cfg, pool);
}

void test_direct_dedupe_and_resident_scales() {
  Fixture f(64, 16);
  Config cfg;
  cfg.fetch_threads = 4;
  cfg.cache_ways = 8;
  cfg.resident_scales = true;
  auto t = make_table(f.fd, 0, f.scale_base, f.row_bytes, f.rows, 0, cfg);
  Pool pool(4);
  std::vector<int32_t> ids = {5, 5, 3, -1, 2, 5, 63};
  std::vector<uint8_t> stage_data;
  std::vector<uint16_t> stage_scales;
  lookup(*t, ids, stage_data, stage_scales, cfg, &pool);
  for (size_t i = 0; i < ids.size(); ++i) check_row(f, ids[i], stage_data, stage_scales,
                                                    static_cast<int64_t>(i), f.row_bytes);
  const Stats s = stats_of(*t);
  CHECK(s.lookup_calls == 1);
  CHECK(s.rows_requested == 6);  // dead id excluded
  CHECK(s.misses == 4);
  CHECK(s.hits == 2);
  CHECK(s.duplicate_hits == 2);
  CHECK(s.reads == 4);
  CHECK(s.slots == 0);
  CHECK(s.pread_ops == 4);  // resident scales: one pread per unique miss
  CHECK(s.scale_read_ns == 0);
  CHECK(s.resident_scales == 1);
  CHECK(s.fetch_threads == 4);
  CHECK(s.fetch_wall_ns >= 0);
  CHECK(s.data_read_ns >= 0);
}

void test_lru_eviction_and_hits() {
  Fixture f(16, 4);
  Config cfg;
  cfg.fetch_threads = 1;
  cfg.cache_ways = 2;
  cfg.resident_scales = true;
  auto t = make_table(f.fd, 0, f.scale_base, f.row_bytes, f.rows,
                      cache_bytes_for_slots(2, f.row_bytes), cfg);
  CHECK(t->slots == 2);
  CHECK(t->sets == 1);
  CHECK(t->ways == 2);
  std::vector<uint8_t> stage_data;
  std::vector<uint16_t> stage_scales;
  auto one = [&](int32_t id) {
    std::vector<int32_t> ids = {id};
    lookup(*t, ids, stage_data, stage_scales, cfg, nullptr);
    check_row(f, id, stage_data, stage_scales, 0, f.row_bytes);
  };
  one(0);
  one(1);  // ages: 0 oldest, 1 newest
  Stats before = stats_of(*t);
  one(0);  // hit, now 1 is oldest
  CHECK(stats_of(*t).hits == before.hits + 1);
  one(2);  // miss, evicts 1 under LRU (FIFO would keep 1 and evict 0)
  CHECK(stats_of(*t).evictions == 1);
  before = stats_of(*t);
  one(0);  // still cached -> hit
  CHECK(stats_of(*t).hits == before.hits + 1);
  before = stats_of(*t);
  one(1);  // was evicted -> miss
  CHECK(stats_of(*t).hits == before.hits);
  CHECK(stats_of(*t).misses == before.misses + 1);
}

void test_parallel_large_batch_and_direct_fallback() {
  Fixture f(500, 8);
  Config cfg;
  cfg.fetch_threads = 4;
  cfg.cache_ways = 4;
  cfg.resident_scales = true;
  // 4 sets x 4 ways = 16 slots; a 300-row unique batch overflows every set
  // and forces the unprotected direct-staging fallback for late misses.
  auto t = make_table(f.fd, 0, f.scale_base, f.row_bytes, f.rows,
                      cache_bytes_for_slots(16, f.row_bytes), cfg);
  CHECK(t->slots == 16);
  CHECK(t->sets == 4);
  Pool pool(4);
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < 300; ++id) ids.push_back(id);
  // Add duplicates after the first occurrence to check batch dedupe under
  // both cached and direct-fallback paths.
  for (int32_t id = 0; id < 300; id += 17) ids.push_back(id);
  std::vector<uint8_t> stage_data;
  std::vector<uint16_t> stage_scales;
  lookup(*t, ids, stage_data, stage_scales, cfg, &pool);
  for (size_t i = 0; i < ids.size(); ++i) check_row(f, ids[i], stage_data, stage_scales,
                                                    static_cast<int64_t>(i), f.row_bytes);
  Stats s = stats_of(*t);
  CHECK(s.rows_requested == static_cast<int64_t>(ids.size()));
  CHECK(s.misses == 300);
  CHECK(s.hits == static_cast<int64_t>(ids.size()) - 300);
  CHECK(s.duplicate_hits == static_cast<int64_t>(ids.size()) - 300);
  CHECK(s.misses + s.hits == s.rows_requested);
  CHECK(s.evictions == 0);  // pending batch slots are protected; excess misses are direct
  CHECK(s.slots == 16);
  CHECK(s.cache_ways == 4);
  CHECK(s.cache_sets == 4);

  // A second pass over the same rows must serve the cached subset from RAM
  // and still produce exact rows for all ids (misses may be evicted/re-read).
  const int64_t hits_before = s.hits;
  const int64_t misses_before = s.misses;
  lookup(*t, ids, stage_data, stage_scales, cfg, &pool);
  for (size_t i = 0; i < ids.size(); ++i) check_row(f, ids[i], stage_data, stage_scales,
                                                    static_cast<int64_t>(i), f.row_bytes);
  s = stats_of(*t);
  CHECK(s.hits - hits_before > 0);
  CHECK(s.evictions > 0);
  CHECK((s.hits - hits_before) + (s.misses - misses_before) ==
        static_cast<int64_t>(ids.size()));
}

void test_non_resident_scales_reads_both_parts() {
  Fixture f(20, 12);
  Config cfg;
  cfg.fetch_threads = 2;
  cfg.cache_ways = 4;
  cfg.resident_scales = false;
  auto t = make_table(f.fd, 0, f.scale_base, f.row_bytes, f.rows,
                      cache_bytes_for_slots(8, f.row_bytes), cfg);
  Pool pool(2);
  std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 0, 1};
  std::vector<uint8_t> stage_data;
  std::vector<uint16_t> stage_scales;
  lookup(*t, ids, stage_data, stage_scales, cfg, &pool);
  for (size_t i = 0; i < ids.size(); ++i) check_row(f, ids[i], stage_data, stage_scales,
                                                    static_cast<int64_t>(i), f.row_bytes);
  const Stats s = stats_of(*t);
  CHECK(s.resident_scales == 0);
  CHECK(s.misses == 6);
  CHECK(s.hits == 2);
  CHECK(s.pread_ops == 12);  // data + scale per unique miss
  CHECK(s.data_read_ns >= 0);
  CHECK(s.scale_read_ns >= 0);
}

void test_ram_path_counters_and_dead_rows() {
  Fixture f(8, 4);
  Config cfg;
  cfg.fetch_threads = 4;
  auto t = make_table(-1, 0, 0, f.row_bytes, f.rows, 0, cfg);
  std::vector<uint8_t> stage_data(3 * 4, 0xaa);
  std::vector<uint16_t> stage_scales(3, 0xbb);
  const int32_t ids[3] = {2, -1, 7};
  lookup_batch(*t, ids, 3, stage_data.data(), stage_scales.data(), f.data.data(),
               f.scales.data(), cfg, nullptr);
  CHECK(std::memcmp(stage_data.data(), f.data.data() + 2 * 4, 4) == 0);
  CHECK(stage_scales[0] == f.scales[2]);
  CHECK(std::memcmp(stage_data.data() + 4, std::vector<uint8_t>(4, 0).data(), 4) == 0);
  CHECK(stage_scales[1] == 0);
  CHECK(std::memcmp(stage_data.data() + 8, f.data.data() + 7 * 4, 4) == 0);
  CHECK(stage_scales[2] == f.scales[7]);
  const Stats s = stats_of(*t);
  CHECK(s.hits == 0);
  CHECK(s.misses == 0);
  CHECK(s.reads == 0);
  CHECK(s.rows_requested == 2);
  CHECK(s.lookup_calls == 1);
  CHECK(s.fetch_wall_ns >= 0);
}

}  // namespace

int main() {
  test_direct_dedupe_and_resident_scales();
  test_lru_eviction_and_hits();
  test_parallel_large_batch_and_direct_fallback();
  test_non_resident_scales_reads_both_parts();
  test_ram_path_counters_and_dead_rows();
  if (g_failures != 0) {
    std::fprintf(stderr, "engram_store_test: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("engram_store_test: PASS\n");
  return 0;
}
