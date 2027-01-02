// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// Sparse row lookups for int8row Engram tables: SSD source with a bounded
// host-RAM row cache, or a full host-RAM table.  Rows are staged through
// pinned host buffers and a stream host callback, so CUDA graphs can replay
// the lookup with stable addresses.  The cache/fetch implementation lives in
// kernels/engram_store.h so its host logic is testable without CUDA.
// The row-store design follows the open-source Engram implementations credited
// in engram_store.h; this wrapper is an independent implementation.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "engram_store.h"
#include "ops.h"

namespace fitqk {
namespace {

using engram_host::Config;
using engram_host::Pool;
using engram_host::Stats;
using engram_host::Table;

int env_int(const char* name, int fallback, int lo, int hi) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value) return fallback;
  return static_cast<int>(std::clamp<long>(parsed, lo, hi));
}

bool env_bool(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  std::string text(value);
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (text == "0" || text == "false" || text == "off" || text == "no") return false;
  if (text == "1" || text == "true" || text == "on" || text == "yes") return true;
  return fallback;
}

Config runtime_config() {
  static const Config cfg = [] {
    Config c;
    c.fetch_threads = env_int("VLLM_ENGRAM_FETCH_THREADS", 8, 1, 64);
    c.cache_ways = env_int("VLLM_ENGRAM_CACHE_WAYS", 8, 1, 64);
    c.resident_scales = env_bool("VLLM_ENGRAM_RESIDENT_SCALES", true);
    return c;
  }();
  return cfg;
}

Pool* runtime_pool(int threads) {
  static Pool* pool = threads > 1 ? new Pool(threads) : nullptr;
  return pool;
}

std::mutex& registry_mutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<int64_t, std::shared_ptr<Table>>& registry() {
  static std::unordered_map<int64_t, std::shared_ptr<Table>> tables;
  return tables;
}

int64_t next_handle() {
  static int64_t id = 0;
  return ++id;
}

struct Lookup {
  std::shared_ptr<Table> table;
  int64_t n = 0;
  const int32_t* host_ids = nullptr;
  uint8_t* stage_data = nullptr;
  uint16_t* stage_scales = nullptr;
  const uint8_t* ram_table = nullptr;
  const uint16_t* ram_scales = nullptr;
  bool once = true;
};

std::unordered_map<int64_t, std::vector<Lookup*>>& captured_lookups() {
  static std::unordered_map<int64_t, std::vector<Lookup*>> lookups;
  return lookups;
}

void run_lookup(void* p) {
  Lookup* L = static_cast<Lookup*>(p);
  const Config cfg = runtime_config();
  Pool* pool = runtime_pool(cfg.fetch_threads);
  engram_host::lookup_batch(*L->table, L->host_ids, L->n, L->stage_data, L->stage_scales,
                            L->ram_table, L->ram_scales, cfg, pool);
  if (L->once) delete L;  // captured graphs keep reusing this record until the table is destroyed
}

}  // namespace

int64_t engram_create(int64_t fd, int64_t data_base, int64_t scale_base,
                      int64_t row_bytes, int64_t total_rows, int64_t cache_bytes) {
  TORCH_CHECK(row_bytes > 0 && row_bytes <= (1 << 20), "row_bytes out of range");
  TORCH_CHECK(total_rows > 0 && total_rows <= INT32_MAX, "total_rows out of range");
  TORCH_CHECK(cache_bytes >= 0, "cache_bytes must be non-negative");
  std::shared_ptr<Table> t;
  try {
    t = engram_host::make_table(static_cast<int>(fd), data_base, scale_base, row_bytes,
                                total_rows, cache_bytes, runtime_config());
  } catch (const std::exception& exc) {
    TORCH_CHECK(false, "Engram row cache setup failed: ", exc.what());
  }
  std::lock_guard<std::mutex> lock(registry_mutex());
  const int64_t handle = next_handle();
  registry()[handle] = std::move(t);
  return handle;
}

void engram_destroy(int64_t handle) {
  // Capture records are owned until the table is destroyed; graphs that replay
  // a lookup must be released before this call.
  std::lock_guard<std::mutex> lock(registry_mutex());
  auto lookups = captured_lookups().find(handle);
  if (lookups != captured_lookups().end()) {
    for (Lookup* lookup : lookups->second) delete lookup;
    captured_lookups().erase(lookups);
  }
  registry().erase(handle);
}

at::Tensor engram_counters(int64_t handle) {
  auto t = std::shared_ptr<Table>();
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = registry().find(handle);
    TORCH_CHECK(it != registry().end(), "unknown Engram table handle ", handle);
    t = it->second;
  }
  const Stats stats = engram_host::stats_of(*t);
  auto out = at::empty({4}, at::kLong);
  auto* p = out.data_ptr<int64_t>();
  p[0] = stats.hits;
  p[1] = stats.misses;
  p[2] = stats.reads;
  p[3] = stats.slots;
  return out;
}

at::Tensor engram_stats(int64_t handle) {
  auto t = std::shared_ptr<Table>();
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = registry().find(handle);
    TORCH_CHECK(it != registry().end(), "unknown Engram table handle ", handle);
    t = it->second;
  }
  const Stats stats = engram_host::stats_of(*t);
  auto out = at::empty({engram_host::kStatsCount}, at::kLong);
  auto* p = out.data_ptr<int64_t>();
  p[0] = stats.hits;
  p[1] = stats.misses;
  p[2] = stats.reads;
  p[3] = stats.slots;
  p[4] = stats.rows_requested;
  p[5] = stats.duplicate_hits;
  p[6] = stats.evictions;
  p[7] = stats.pread_ops;
  p[8] = stats.data_read_ns;
  p[9] = stats.scale_read_ns;
  p[10] = stats.fetch_wall_ns;
  p[11] = stats.lookup_calls;
  p[12] = stats.cache_ways;
  p[13] = stats.cache_sets;
  p[14] = stats.resident_scales;
  p[15] = stats.fetch_threads;
  return out;
}

void engram_lookup(int64_t handle, const at::Tensor& ids, const at::Tensor& host_ids,
                   const at::Tensor& stage_data, const at::Tensor& stage_scales,
                   const at::Tensor& raw_data, const at::Tensor& raw_scales,
                   const at::Tensor& ram_table, const at::Tensor& ram_scales) {
  std::shared_ptr<Table> t;
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = registry().find(handle);
    TORCH_CHECK(it != registry().end(), "unknown Engram table handle ", handle);
    t = it->second;
  }
  const int64_t n = ids.numel();
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.is_contiguous(),
              "ids must be a contiguous int32 CUDA tensor");
  TORCH_CHECK(host_ids.is_cpu() && host_ids.scalar_type() == at::kInt && host_ids.is_contiguous() &&
                  host_ids.numel() >= n,
              "host_ids must be a pinned int32 CPU tensor with at least n elements");
  TORCH_CHECK(stage_data.is_cpu() && stage_data.scalar_type() == at::kByte &&
                  stage_data.is_contiguous() && stage_data.dim() == 2 &&
                  stage_data.size(0) >= n && stage_data.size(1) == t->row_bytes,
              "bad stage_data");
  TORCH_CHECK(stage_scales.is_cpu() && stage_scales.scalar_type() == at::kHalf &&
                  stage_scales.is_contiguous() && stage_scales.numel() >= n,
              "bad stage_scales");
  TORCH_CHECK(raw_data.is_cuda() && raw_data.scalar_type() == at::kByte &&
                  raw_data.is_contiguous() && raw_data.dim() == 2 && raw_data.size(0) >= n &&
                  raw_data.size(1) == t->row_bytes,
              "bad raw_data");
  TORCH_CHECK(raw_scales.is_cuda() && raw_scales.scalar_type() == at::kHalf &&
                  raw_scales.is_contiguous() && raw_scales.numel() >= n,
              "bad raw_scales");
  const bool ram = ram_table.numel() > 0;
  if (ram) {
    TORCH_CHECK(ram_table.is_cpu() && ram_table.scalar_type() == at::kByte &&
                    ram_table.is_contiguous() && ram_table.dim() == 2 &&
                    ram_table.size(0) == t->total_rows && ram_table.size(1) == t->row_bytes,
                "bad ram_table");
    TORCH_CHECK(ram_scales.is_cpu() && ram_scales.scalar_type() == at::kHalf &&
                    ram_scales.is_contiguous() && ram_scales.numel() == t->total_rows,
                "bad ram_scales");
  } else {
    TORCH_CHECK(!t->slots || t->fd >= 0, "SSD Engram table has no file descriptor");
  }
  if (n == 0) return;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ids.device().index()).stream();
  cudaStreamCaptureStatus status;
  TORCH_CHECK(cudaStreamIsCapturing(stream, &status) == cudaSuccess);
  auto* L = new Lookup{};
  L->table = t;
  L->n = n;
  L->host_ids = host_ids.data_ptr<int32_t>();
  L->stage_data = stage_data.data_ptr<uint8_t>();
  L->stage_scales = reinterpret_cast<uint16_t*>(stage_scales.data_ptr());
  L->ram_table = ram ? ram_table.data_ptr<uint8_t>() : nullptr;
  L->ram_scales = ram ? reinterpret_cast<const uint16_t*>(ram_scales.data_ptr()) : nullptr;
  L->once = status == cudaStreamCaptureStatusNone;
  const auto check = [](cudaError_t e) {
    TORCH_CHECK(e == cudaSuccess, "Engram lookup: ", cudaGetErrorString(e));
  };
  cudaError_t err = cudaMemcpyAsync(const_cast<int32_t*>(L->host_ids), ids.data_ptr<int32_t>(),
                                    n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    delete L;
    check(err);
  }
  err = cudaLaunchHostFunc(stream, run_lookup, L);
  if (err != cudaSuccess) {
    delete L;
    check(err);
  }
  // After the launch succeeds, the callback owns a one-shot record; a
  // captured record is kept by the table registry until engram_destroy.
  if (!L->once) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    captured_lookups()[handle].push_back(L);
  }
  err = cudaMemcpyAsync(raw_data.data_ptr<uint8_t>(), stage_data.data_ptr<uint8_t>(),
                        n * t->row_bytes, cudaMemcpyHostToDevice, stream);
  check(err);
  err = cudaMemcpyAsync(raw_scales.data_ptr(), stage_scales.data_ptr(),
                        n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
  check(err);
}

}  // namespace fitqk
