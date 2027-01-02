// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// DeepSeek-V4.1 SM80 helpers for the 584-byte V4 FP8 MLA KV record.
// The 584-byte V4 FP8 MLA record layout follows vLLM's DeepSeek-V4.1/FlashMLA
// definition (upstream PR #66497, Apache-2.0); this kernel is an independent
// implementation of the writer.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "ops.h"

namespace fitqk {
namespace {

constexpr int kRowBytes = 584;
constexpr int kValueBytes = 576;
constexpr int kDim = 512;
constexpr int kNope = 448;
constexpr int kRope = 64;
constexpr int kThreads = 256;

// E4M3 conversion by bit manipulation: nearest-even and saturating at 448.
__device__ __forceinline__ uint8_t encode_e4m3(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  float a = fabsf(value);
  if (!(a == a)) return static_cast<uint8_t>(sign | 0x7fu);
  if (a > 448.0f) a = 448.0f;
  if (a >= 0.015625f) {
    const uint32_t abits = __float_as_uint(a);
    int exponent = static_cast<int>((abits >> 23) & 0xffu) - 127;
    const float mantissa = __uint_as_float((abits & 0x7fffffu) | 0x3f800000u);
    int m = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (m == 8) {
      m = 0;
      ++exponent;
    }
    int exp_enc = exponent + 7;
    if (exp_enc > 15) {
      exp_enc = 15;
      m = 6;
    }
    return static_cast<uint8_t>(sign | (exp_enc << 3) | m);
  }
  int code = __float2int_rn(a * 512.0f);
  if (code > 8) code = 8;
  return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

__global__ void __launch_bounds__(kThreads) store_v4_compressed_records_kernel(
    const __nv_bfloat16* __restrict__ latent,
    const int64_t* __restrict__ positions,
    const void* __restrict__ slots,
    bool slots64,
    const float* __restrict__ cos_sin,
    uint8_t* __restrict__ cache,
    int64_t cache_block_size,
    int64_t cache_block_stride,
    int64_t tokens,
    int compress_ratio) {
  const int64_t token = blockIdx.x;
  if (token >= tokens) return;
  const int64_t slot = slots64 ? static_cast<const int64_t*>(slots)[token]
                               : static_cast<const int32_t*>(slots)[token];
  if (slot < 0) return;
  const int64_t position = positions[token];
  if ((position + 1) % compress_ratio != 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  uint8_t* page = cache + (slot / cache_block_size) * cache_block_stride;
  const int64_t row = slot % cache_block_size;
  uint8_t* values = page + row * kValueBytes;
  uint8_t* scales = page + cache_block_size * kValueBytes + row * 8;
  const __nv_bfloat16* src = latent + token * kDim;

  if (warp < 7) {
    const int base = warp * 64 + lane;
    const float x0 = __bfloat162float(src[base]);
    const float x1 = __bfloat162float(src[base + 32]);
    float amax = warp_max(fmaxf(fabsf(x0), fabsf(x1)));
    amax = fmaxf(amax, 1e-4f);
    const float exponent = ceilf(log2f(amax / 448.0f));
    const float inv_scale = exp2f(-exponent);
    const float q0 = fminf(fmaxf(x0 * inv_scale, -448.0f), 448.0f);
    const float q1 = fminf(fmaxf(x1 * inv_scale, -448.0f), 448.0f);
    values[base] = encode_e4m3(q0);
    values[base + 32] = encode_e4m3(q1);
    if (lane == 0) {
      const float encoded = fminf(fmaxf(exponent + 127.0f, 0.0f), 255.0f);
      scales[warp] = static_cast<uint8_t>(encoded);
      if (warp == 6) scales[7] = 0;
    }
    return;
  }
  // RoPE dims 448..511 are stored as BF16 pairs in the value tail.
  const int pair = lane;
  const int64_t group_start = (position / compress_ratio) * compress_ratio;
  const float c = cos_sin[group_start * kRope + pair];
  const float s = cos_sin[group_start * kRope + 32 + pair];
  const float even = __bfloat162float(src[kNope + 2 * pair]);
  const float odd = __bfloat162float(src[kNope + 2 * pair + 1]);
  const __nv_bfloat16 out_even = __float2bfloat16_rn(even * c - odd * s);
  const __nv_bfloat16 out_odd = __float2bfloat16_rn(odd * c + even * s);
  auto* dst = reinterpret_cast<__nv_bfloat16*>(values + kNope);
  dst[2 * pair] = out_even;
  dst[2 * pair + 1] = out_odd;
}

}  // namespace

void v41_store_compressed_records(const at::Tensor& latent, const at::Tensor& positions,
                                  const at::Tensor& slots, const at::Tensor& cos_sin,
                                  const at::Tensor& cache, int64_t compress_ratio) {
  TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2, "compress_ratio must be 1 or 2");
  TORCH_CHECK(latent.is_cuda() && latent.scalar_type() == at::kBFloat16 &&
                  latent.is_contiguous() && latent.dim() == 2 && latent.size(1) == kDim,
              "latent must be a contiguous bf16 CUDA matrix [tokens, 512]");
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == at::kLong &&
                  positions.is_contiguous() && positions.dim() == 1,
              "positions must be a contiguous int64 CUDA vector");
  TORCH_CHECK(slots.is_cuda() && slots.is_contiguous() && slots.dim() == 1 &&
                  (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt),
              "slots must be a contiguous int32/int64 CUDA vector");
  TORCH_CHECK(cos_sin.is_cuda() && cos_sin.scalar_type() == at::kFloat &&
                  cos_sin.is_contiguous() && cos_sin.dim() == 2 && cos_sin.size(1) == kRope,
              "cos_sin must be a contiguous float32 CUDA matrix [positions, 64]");
  TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == at::kByte &&
                  cache.stride(-1) == 1 && cache.dim() == 3 && cache.size(2) == kRowBytes,
              "cache must be uint8 CUDA [blocks, block_size, 584]");
  const int64_t tokens = slots.numel();
  TORCH_CHECK(positions.numel() >= tokens && latent.size(0) >= tokens,
              "slots length exceeds latent/positions");
  if (tokens == 0) return;
  const c10::cuda::CUDAGuard guard(latent.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  store_v4_compressed_records_kernel<<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(latent.data_ptr()),
      positions.data_ptr<int64_t>(),
      slots.data_ptr(),
      slots.scalar_type() == at::kLong,
      cos_sin.data_ptr<float>(),
      cache.data_ptr<uint8_t>(),
      cache.size(1),
      cache.stride(0),
      tokens,
      static_cast<int>(compress_ratio));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitqk
