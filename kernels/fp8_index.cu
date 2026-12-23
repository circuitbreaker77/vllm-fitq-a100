// SPDX-License-Identifier: Apache-2.0
// FP8 (E4M3) queries and keys for a sparse-attention indexer, on a card without FP8 instructions.
//
// One power-of-two scale per vector of 128 values: the smallest that brings its largest value to at most 448, the largest E4M3 number.
// Same rules as vLLM's kernels for newer cards (models/mistral/mistral5/nvidia/indexer.py), with the conversion done in integers.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include "ops.h"

namespace fitqk {
namespace {

constexpr int kDim = 128, kRecord = kDim + 4;  // a cached key: 128 bytes, and its scale (fp32) at the end of the page

__device__ __forceinline__ uint8_t to_e4m3(float v) {  // |v| <= 448; nearest, ties to even
  const uint32_t bits = __float_as_uint(v), sign = (bits >> 24) & 0x80u, mag = bits & 0x7fffffffu;
  if (mag < 0x3c800000u) return uint8_t(sign | uint32_t(__float2int_rn(__uint_as_float(mag) * 512.0f)));  // below 2^-6: steps of 2^-9
  return uint8_t(sign | (((mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20) - (120u << 3)));
}

__device__ __forceinline__ float scale_for(float peak, float floor) {
  return __uint_as_float((__float_as_uint(fmaxf(peak, floor) / 448.0f) + 0x007fffffu) & 0x7f800000u);
}

// One vector per warp, four values per lane.
__device__ __forceinline__ float quantize(const float (&v)[4], float floor, uint32_t& code) {
  float peak = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) peak = fmaxf(peak, fabsf(v[i]));
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  const float scale = scale_for(peak, floor), inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  code = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) code |= uint32_t(to_e4m3(fmaxf(-448.0f, fminf(448.0f, v[i] * inv)))) << (8 * i);
  return scale;
}

__global__ void queries(const __nv_bfloat16* q, const __nv_bfloat16* w, int64_t q_row, int64_t w_row, int heads, int padded, float w_scale, float floor, uint32_t* out, float* w_out) {
  const int lane = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
  uint32_t code = 0;
  float weight = 0;
  if (head < heads) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(q[row * q_row + head * kDim + 4 * lane + i]);
    weight = __bfloat162float(w[row * w_row + head]) * quantize(v, floor, code) * w_scale;
  }
  out[(int64_t(row) * padded + head) * (kDim / 4) + lane] = code;
  if (!lane) w_out[int64_t(row) * padded + head] = weight;
}

__global__ void keys(const __nv_bfloat16* k, int64_t k_row, const __nv_bfloat16* gain, const __nv_bfloat16* bias, float eps, const int64_t* slots, uint8_t* cache, int64_t page_bytes, int page_keys, float floor) {
  const int lane = threadIdx.x, row = blockIdx.x;
  const int64_t slot = slots[row];
  if (slot < 0) return;
  float v[4], mean = 0, var = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[i] = __bfloat162float(k[row * k_row + 4 * lane + i]); mean += v[i]; }
  for (int d = 16; d; d >>= 1) mean += __shfl_xor_sync(~0u, mean, d);
  mean *= 1.0f / kDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
  for (int d = 16; d; d >>= 1) var += __shfl_xor_sync(~0u, var, d);
  const float inv = rsqrtf(var * (1.0f / kDim) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)  // the layer norm's output is bf16
    v[i] = __bfloat162float(__float2bfloat16_rn((v[i] - mean) * inv * __bfloat162float(gain[4 * lane + i]) + __bfloat162float(bias[4 * lane + i])));
  uint32_t code;
  const float scale = quantize(v, floor, code);
  uint8_t* page = cache + slot / page_keys * page_bytes;
  const int64_t at = slot % page_keys;
  reinterpret_cast<uint32_t*>(page + at * kDim)[lane] = code;
  if (!lane) reinterpret_cast<float*>(page + int64_t(page_keys) * kDim)[at] = scale;
}

bool bf16_rows(const at::Tensor& t, int64_t dim) { return t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == dim && t.stride(-1) == 1; }

}  // namespace

std::tuple<at::Tensor, at::Tensor> fp8_queries(at::Tensor q, at::Tensor w, int64_t padded, double w_scale, double floor) {
  const int64_t rows = q.size(0), heads = q.size(1);
  TORCH_CHECK(bf16_rows(q, 3) && q.size(2) == kDim && q.stride(1) == kDim, "queries must be bf16 [tokens, heads, 128]");
  TORCH_CHECK(bf16_rows(w, 2) && w.size(0) == rows && w.size(1) == heads && padded >= heads, "head weights must be bf16 [tokens, heads]");
  auto out = at::empty({rows, padded, kDim}, q.options().dtype(at::kByte)), w_out = at::empty({rows, padded}, q.options().dtype(at::kFloat));
  if (!rows) return {out, w_out};
  const c10::cuda::CUDAGuard guard(q.device());
  queries<<<dim3(padded, rows), 32, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      q.stride(0), w.stride(0), heads, padded, w_scale, floor, reinterpret_cast<uint32_t*>(out.data_ptr()), w_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, w_out};
}

void fp8_keys(at::Tensor k, at::Tensor gain, at::Tensor bias, double eps, at::Tensor slots, at::Tensor cache, double floor) {
  const int64_t rows = std::min(k.size(0), slots.size(0));  // k may be padded to the size of a CUDA graph
  TORCH_CHECK(bf16_rows(k, 2) && k.size(1) == kDim, "keys must be bf16 [tokens, 128]");
  TORCH_CHECK(bf16_rows(gain, 1) && bf16_rows(bias, 1) && gain.numel() == kDim && bias.numel() == kDim, "the key norm must be bf16 [128]");
  TORCH_CHECK(slots.scalar_type() == at::kLong && slots.dim() == 1 && slots.is_contiguous(), "slots must be int64 [tokens]");
  TORCH_CHECK(cache.scalar_type() == at::kByte && cache.dim() == 3 && cache.size(2) == kRecord && cache.stride(0) >= cache.size(1) * kRecord, "the key cache must be uint8 [pages, keys, 132]");
  if (!rows) return;
  const c10::cuda::CUDAGuard guard(k.device());
  keys<<<rows, 32, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), reinterpret_cast<const __nv_bfloat16*>(gain.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()), eps, slots.data_ptr<int64_t>(), cache.data_ptr<uint8_t>(), cache.stride(0), cache.size(1), floor);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitqk
