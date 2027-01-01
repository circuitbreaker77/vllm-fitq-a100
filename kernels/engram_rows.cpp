// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// Sparse row lookups for int8row Engram tables: SSD source with a bounded
// host-RAM row cache, or a full host-RAM table.  Rows are staged through
// pinned host buffers and a stream host callback, so CUDA graphs can replay
// the lookup with stable addresses.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "ops.h"

namespace fitqk {
namespace {

struct Table {
  int fd = -1;
  int64_t data_base = 0, scale_base = 0;
  int64_t row_bytes = 0, total_rows = 0;
  size_t slots = 0;
  std::vector<uint8_t> cache_data;
  std::vector<uint16_t> cache_scales;
  std::vector<int64_t> slot_row;
  std::unordered_map<int64_t, size_t> cache_map;
  size_t next_slot = 0;
  int64_t hits = 0, misses = 0, reads = 0;
  std::mutex mu;
};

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

bool pread_all(int fd, void* dst, size_t n, int64_t off) {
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

void die(const char* what, int64_t row) {
  std::fprintf(stderr, "vllm-fitq: Engram row %lld: %s\n", static_cast<long long>(row), what);
  std::abort();
}

void fetch_row(Table& t, int64_t id, const uint8_t* ram_table, const uint16_t* ram_scales,
               uint8_t* dst_data, uint16_t* dst_scale) {
  if (ram_table != nullptr) {
    std::memcpy(dst_data, ram_table + id * t.row_bytes, static_cast<size_t>(t.row_bytes));
    *dst_scale = ram_scales[id];
    return;
  }
  if (t.slots > 0) {
    auto it = t.cache_map.find(id);
    if (it != t.cache_map.end()) {
      ++t.hits;
      const size_t slot = it->second;
      std::memcpy(dst_data, t.cache_data.data() + slot * t.row_bytes,
                  static_cast<size_t>(t.row_bytes));
      *dst_scale = t.cache_scales[slot];
      return;
    }
    ++t.misses;
    if (t.slot_row[t.next_slot] >= 0) t.cache_map.erase(t.slot_row[t.next_slot]);
    const size_t slot = t.next_slot;
    t.next_slot = (t.next_slot + 1) % t.slots;
    ++t.reads;
    if (!pread_all(t.fd, t.cache_data.data() + slot * t.row_bytes,
                   static_cast<size_t>(t.row_bytes),
                   t.data_base + id * t.row_bytes))
      die("read failed", id);
    if (!pread_all(t.fd, &t.cache_scales[slot], 2, t.scale_base + id * 2))
      die("scale read failed", id);
    t.slot_row[slot] = id;
    t.cache_map[id] = slot;
    std::memcpy(dst_data, t.cache_data.data() + slot * t.row_bytes,
                static_cast<size_t>(t.row_bytes));
    *dst_scale = t.cache_scales[slot];
    return;
  }
  ++t.reads;
  if (!pread_all(t.fd, dst_data, static_cast<size_t>(t.row_bytes),
                 t.data_base + id * t.row_bytes))
    die("read failed", id);
  if (!pread_all(t.fd, dst_scale, 2, t.scale_base + id * 2))
    die("scale read failed", id);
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

void run_lookup(void* p) {
  std::unique_ptr<Lookup> L(static_cast<Lookup*>(p));
  Table& t = *L->table;
  {
    std::lock_guard<std::mutex> lock(t.mu);
    for (int64_t i = 0; i < L->n; ++i) {
      const int64_t id = L->host_ids[i];
      if (id < -1 || id >= t.total_rows) die("id is outside the table", id);
      uint8_t* data = L->stage_data + i * t.row_bytes;
      if (id < 0) {
        std::memset(data, 0, static_cast<size_t>(t.row_bytes));
        L->stage_scales[i] = 0;
      } else {
        fetch_row(t, id, L->ram_table, L->ram_scales, data, &L->stage_scales[i]);
      }
    }
  }
  if (!L->once) L.release();  // captured graphs keep reusing this record
}

}  // namespace

int64_t engram_create(int64_t fd, int64_t data_base, int64_t scale_base,
                      int64_t row_bytes, int64_t total_rows, int64_t cache_bytes) {
  TORCH_CHECK(row_bytes > 0 && row_bytes <= (1 << 20), "row_bytes out of range");
  TORCH_CHECK(total_rows > 0 && total_rows <= INT32_MAX, "total_rows out of range");
  TORCH_CHECK(cache_bytes >= 0, "cache_bytes must be non-negative");
  auto t = std::make_shared<Table>();
  t->fd = static_cast<int>(fd);
  t->data_base = data_base;
  t->scale_base = scale_base;
  t->row_bytes = row_bytes;
  t->total_rows = total_rows;
  if (cache_bytes > 0) {
    const size_t entry = static_cast<size_t>(row_bytes) + 2;
    t->slots = static_cast<size_t>(cache_bytes) / entry;
    if (t->slots > 0) {
      t->cache_data.resize(t->slots * static_cast<size_t>(row_bytes));
      t->cache_scales.resize(t->slots);
      t->slot_row.assign(t->slots, -1);
      t->cache_map.reserve(std::min<size_t>(t->slots, 1u << 20));
    }
  }
  std::lock_guard<std::mutex> lock(registry_mutex());
  const int64_t handle = next_handle();
  registry()[handle] = std::move(t);
  return handle;
}

void engram_destroy(int64_t handle) {
  std::lock_guard<std::mutex> lock(registry_mutex());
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
  auto out = at::empty({4}, at::kLong);
  {
    std::lock_guard<std::mutex> lock(t->mu);
    auto* p = out.data_ptr<int64_t>();
    p[0] = t->hits;
    p[1] = t->misses;
    p[2] = t->reads;
    p[3] = static_cast<int64_t>(t->slots);
  }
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
  auto ok = [](cudaError_t e) { TORCH_CHECK(e == cudaSuccess, "Engram lookup: ", cudaGetErrorString(e)); };
  ok(cudaMemcpyAsync(const_cast<int32_t*>(L->host_ids), ids.data_ptr<int32_t>(),
                     n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  ok(cudaLaunchHostFunc(stream, run_lookup, L));
  ok(cudaMemcpyAsync(raw_data.data_ptr<uint8_t>(), stage_data.data_ptr<uint8_t>(),
                     n * t->row_bytes, cudaMemcpyHostToDevice, stream));
  ok(cudaMemcpyAsync(raw_scales.data_ptr(), stage_scales.data_ptr(),
                     n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
}

}  // namespace fitqk
