// SPDX-License-Identifier: Apache-2.0
// y' = y + (x P) Q^T for a few directions: published weight edits and LoRA adapters (edits.py). One launch, one block per row, sums in fp32.
#include "layer.cuh"
#include "ops.h"

namespace fitqk {

constexpr int kRankThreads = 1024, kMaxRank = 16;

// x [rows, stride] with k values used; the change goes to the outputs first .. first + count - 1, the others are copied.
__global__ void __launch_bounds__(kRankThreads) low_rank_rows(const __nv_bfloat16* y, const __nv_bfloat16* x, int64_t stride, const float* P, const float* Q,
                                                              int n, int k, int first, int count, int rank, __nv_bfloat16* out) {
  __shared__ float part[kRankThreads / 32][kMaxRank];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float sum[kMaxRank] = {};
  const __nv_bfloat16* row = x + int64_t(blockIdx.x) * stride;
  for (int i = tid; i < k; i += kRankThreads) {
    const float v = __bfloat162float(row[i]);
    for (int j = 0; j < rank; ++j) sum[j] += v * P[int64_t(i) * rank + j];
  }
  for (int j = 0; j < rank; ++j) {
    for (int d = 16; d; d >>= 1) sum[j] += __shfl_xor_sync(~0u, sum[j], d);
    if (!lane) part[warp][j] = sum[j];
  }
  __syncthreads();
  for (int j = 0; j < rank; ++j) {
    sum[j] = 0;
    for (int w = 0; w < kRankThreads / 32; ++w) sum[j] += part[w][j];
  }
  const int64_t at = int64_t(blockIdx.x) * n;
  for (int c = tid; c < n; c += kRankThreads) {
    float v = __bfloat162float(y[at + c]);
    if (c >= first && c < first + count)
      for (int j = 0; j < rank; ++j) v += sum[j] * Q[int64_t(c - first) * rank + j];
    out[at + c] = __float2bfloat16_rn(v);
  }
}

at::Tensor low_rank(at::Tensor y, at::Tensor x, at::Tensor p, at::Tensor q, int64_t first) {
  const int64_t rows = y.size(0), n = y.size(1), k = p.size(0), rank = p.size(1), count = q.size(0);
  TORCH_CHECK(y.is_cuda() && y.dim() == 2 && y.is_contiguous() && y.scalar_type() == at::kBFloat16, "y must be a contiguous bf16 CUDA matrix");
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) == rows && x.size(1) == k && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16, "x must be bf16 [rows, inputs]");
  TORCH_CHECK(p.is_contiguous() && q.is_contiguous() && q.size(1) == rank && p.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat, "directions must be fp32");
  TORCH_CHECK(rank >= 1 && rank <= kMaxRank && first >= 0 && first + count <= n, "bad rank or place");
  auto out = at::empty_like(y);
  if (!rows) return out;
  const c10::cuda::CUDAGuard guard(y.device());
  low_rank_rows<<<rows, kRankThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), rows > 1 ? x.stride(0) : k, p.data_ptr<float>(),
      q.data_ptr<float>(), n, k, first, count, rank, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace fitqk
