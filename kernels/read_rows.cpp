// SPDX-License-Identifier: Apache-2.0
// Scattered rows of a table on an SSD, read by many threads at once: an NVMe drive is only fast with many reads in flight.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "ops.h"

namespace fitqk {
namespace {

class Pool {  // workers sleep between calls; one call at a time
 public:
  explicit Pool(int threads) {
    for (int i = 0; i < threads; ++i) std::thread([this] { work(); }).detach();
    size_ = threads;
  }
  void run(int workers, const std::function<void()>& job) {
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
      start_.wait(lock, [&] { return wanted_ > 0; });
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
};

constexpr int kThreads = 64;
constexpr int64_t kBatch = 4;  // rows a thread takes at a time: few, so that a single token (24 rows) already uses several threads

// Reads the rows; returns the first row that failed (and sets `error`), or -1. Never throws: it also runs as a CUDA host function.
int64_t read_all(int fd, int64_t base, const int64_t* id, int64_t n, int64_t width, uint8_t* to, int& error) {
  static Pool* pool = new Pool(kThreads);  // never destroyed: its threads outlive static destructors
  std::atomic<int64_t> next{0}, bad{-1};
  std::atomic<int> err{0};
  auto job = [&] {
    for (int64_t i; (i = next.fetch_add(kBatch)) < n && bad < 0;)
      for (int64_t r = i; r < std::min(i + kBatch, n); ++r)
        for (int64_t at = 0; at < width;) {
          const ssize_t got = pread(fd, to + r * width + at, width - at, base + id[r] * width + at);
          if (got > 0) { at += got; continue; }
          if (got < 0 && errno == EINTR) continue;
          err = got < 0 ? errno : 0;
          bad = r;
          return;
        }
  };
  if (n) pool->run(int(std::min<int64_t>(kThreads, (n + kBatch - 1) / kBatch)), job);
  error = err;
  return bad;
}

struct Lookup {  // everything one host function call needs; a recorded graph keeps using it
  int fd;
  int64_t base, total, n, width;
  int32_t* ids;
  int64_t* rows;
  uint8_t* host;
  bool once;
};

void run_lookup(void* p) {
  Lookup* L = static_cast<Lookup*>(p);
  int64_t live = 0;
  // For a dead row (-1) row 0 is read, then overwritten with zeros.
  bool dead = false;
  for (int64_t i = 0; i < L->n; ++i) {
    const int32_t v = L->ids[i];
    if (v < -1 || v >= L->total) {
      fprintf(stderr, "vllm-fitq: n-gram row %d is outside the table (%lld rows). Stopping instead of answering wrongly.\n", v, (long long)L->total);
      abort();
    }
    dead |= v < 0;
    live += v >= 0;
    L->rows[i] = v < 0 ? 0 : v;
  }
  int error = 0;
  const int64_t bad = live ? read_all(L->fd, L->base, L->rows, L->n, L->width, L->host, error) : -1;
  if (bad >= 0) {
    fprintf(stderr, "vllm-fitq: n-gram row %lld could not be read (%s). Stopping instead of answering wrongly.\n", (long long)L->rows[bad], error ? strerror(error) : "past the end of the file");
    abort();
  }
  if (dead)
    for (int64_t i = 0; i < L->n; ++i)
      if (L->ids[i] < 0) memset(L->host + i * L->width, 0, L->width);
  if (L->once) delete L;
}

}  // namespace

// The same on the card's stream, without making Python wait: ids to the host, read, rows to the card. All three steps can be recorded
// in a CUDA graph (cudaLaunchHostFunc is allowed there, and runs again at every replay). The buffers must outlive the graph.
void lookup_rows(int64_t fd, int64_t base, int64_t total, const at::Tensor& ids, at::Tensor host_ids, at::Tensor host_rows, at::Tensor host, at::Tensor raw) {
  const int64_t n = ids.numel(), width = raw.size(1);
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.is_contiguous(), "ids must be a contiguous int32 CUDA tensor");
  TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == at::kByte && raw.is_contiguous() && raw.dim() == 2 && raw.size(0) == n, "raw must be a contiguous uint8 CUDA matrix with one row per id");
  TORCH_CHECK(host_ids.is_pinned() && host_ids.scalar_type() == at::kInt && host_ids.numel() >= n && host_rows.scalar_type() == at::kLong && host_rows.device().is_cpu() && host_rows.numel() >= n &&
              host.is_pinned() && host.scalar_type() == at::kByte && host.is_contiguous() && host.dim() == 2 && host.size(0) >= n && host.size(1) == width, "bad host buffers");
  if (!n) return;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ids.device().index()).stream();
  cudaStreamCaptureStatus status;
  TORCH_CHECK(cudaStreamIsCapturing(stream, &status) == cudaSuccess);
  auto* L = new Lookup{int(fd), base, total, n, width, host_ids.data_ptr<int32_t>(), host_rows.data_ptr<int64_t>(), host.data_ptr<uint8_t>(), status == cudaStreamCaptureStatusNone};
  auto ok = [](cudaError_t e) { TORCH_CHECK(e == cudaSuccess, "lookup_rows: ", cudaGetErrorString(e)); };
  ok(cudaMemcpyAsync(L->ids, ids.data_ptr<int32_t>(), n * 4, cudaMemcpyDeviceToHost, stream));
  ok(cudaLaunchHostFunc(stream, run_lookup, L));
  ok(cudaMemcpyAsync(raw.data_ptr<uint8_t>(), host.data_ptr<uint8_t>(), n * width, cudaMemcpyHostToDevice, stream));
}

void read_rows(int64_t fd, int64_t base, const at::Tensor& ids, at::Tensor out) {
  TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == at::kLong && ids.is_contiguous(), "ids must be a contiguous int64 CPU tensor");
  TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == at::kByte && out.is_contiguous() && out.dim() == 2 && out.size(0) == ids.numel(),
              "out must be a contiguous uint8 CPU matrix with one row per id");
  int error = 0;
  const int64_t bad = read_all(int(fd), base, ids.data_ptr<int64_t>(), ids.numel(), out.size(1), out.data_ptr<uint8_t>(), error);
  TORCH_CHECK(bad < 0, "read_rows: row ", bad >= 0 ? ids.data_ptr<int64_t>()[bad] : -1, " could not be read (", error ? strerror(error) : "past the end of the file", ")");
}

}  // namespace fitqk
