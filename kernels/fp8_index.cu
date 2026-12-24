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

constexpr int kMaxPool = 8;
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

// Orthonormal Hadamard transform of the warp's 128 values, four per lane.
__device__ __forceinline__ void hadamard(float (&v)[4]) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
  for (int step = 1; step < 32; step <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(~0u, v[i], step);
      v[i] = threadIdx.x & step ? other - v[i] : v[i] + other;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__global__ void rotated(const __nv_bfloat16* q, float floor, uint32_t* out, float* scales) {
  const int lane = threadIdx.x;
  const int64_t row = blockIdx.x + int64_t(blockIdx.y) * gridDim.x;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(q[row * kDim + 4 * lane + i]);
  hadamard(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = round_bf16(v[i]);
  uint32_t code;
  const float scale = quantize(v, floor, code);
  out[row * (kDim / 4) + lane] = code;
  if (!lane) scales[row] = scale;
}

// One key per group of `pool` tokens. `slots[t]` is the group's place in the key cache if token t completes it, else negative.
// `ring_slots[t]` = block * ring + position % ring: the token's place in its request's ring of recent keys and gates. The members that
// came with an earlier step are read there; those of this step from `k` and `gate`. So a group may start and end in any two steps.
__global__ void pooled(const __nv_bfloat16* k, const __nv_bfloat16* gate, int64_t k_row, int64_t gate_row, const float* bias, int pool, const int64_t* slots, const int64_t* ring_slots,
                       const __nv_bfloat16* rings, int64_t ring_bytes, int64_t gate_at, int ring, uint8_t* cache, int64_t page_bytes, int page_keys, float floor) {
  const int lane = threadIdx.x, token = blockIdx.x;
  const int64_t slot = slots[token], here = ring_slots[token];
  if (slot < 0 || here < 0) return;
  const int64_t block = here / ring;
  const __nv_bfloat16* held = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(rings) + block * ring_bytes);
  float key[kMaxPool][4], score[kMaxPool][4];
  bool now = true;  // members from the last to the first: once one is from an earlier step, so are the rest
  for (int back = 0; back < pool; ++back) {
    const int m = pool - 1 - back, t = token - back;
    now = now && t >= 0 && ring_slots[t] >= 0 && ring_slots[t] / ring == block;
    const int64_t at = (here % ring - back + ring) % ring * kDim;
    const __nv_bfloat16 *from = now ? k + t * k_row : held + at, *from_gate = now ? gate + t * gate_row : held + gate_at + at;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      key[m][i] = __bfloat162float(from[4 * lane + i]);
      score[m][i] = __bfloat162float(from_gate[4 * lane + i]) + bias[m * kDim + 4 * lane + i];
    }
  }
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // softmax over the members, separately for each of the 128 values
    float top = score[0][i], sum = 0, total = 0;
    for (int m = 1; m < pool; ++m) top = fmaxf(top, score[m][i]);
    for (int m = 0; m < pool; ++m) {
      const float p = expf(score[m][i] - top);
      total += p;
      sum += key[m][i] * p;
    }
    v[i] = round_bf16(sum / total);
  }
  hadamard(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = round_bf16(v[i]);
  uint32_t code;
  const float scale = quantize(v, floor, code);
  uint8_t* page = cache + slot / page_keys * page_bytes;
  const int64_t at = slot % page_keys;
  reinterpret_cast<uint32_t*>(page + at * kDim)[lane] = code;
  if (!lane) reinterpret_cast<float*>(page + int64_t(page_keys) * kDim)[at] = scale;
}

// Afterwards: the last `ring` tokens of each request go into its ring.
__global__ void remember(const __nv_bfloat16* k, const __nv_bfloat16* gate, int64_t k_row, int64_t gate_row, int tokens, const int64_t* ring_slots, __nv_bfloat16* rings, int64_t ring_bytes, int64_t gate_at, int ring) {
  const int lane = threadIdx.x, token = blockIdx.x;
  const int64_t here = ring_slots[token];
  if (here < 0) return;
  const int64_t block = here / ring;
  if (token + ring < tokens && ring_slots[token + ring] >= 0 && ring_slots[token + ring] / ring == block) return;  // a later token takes this place
  __nv_bfloat16* held = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(rings) + block * ring_bytes) + here % ring * kDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    held[4 * lane + i] = k[token * k_row + 4 * lane + i];
    held[gate_at + 4 * lane + i] = gate[token * gate_row + 4 * lane + i];
  }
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

std::tuple<at::Tensor, at::Tensor> fp8_rotated(at::Tensor q, double floor) {
  TORCH_CHECK(bf16_rows(q, 2) && q.size(1) == kDim && q.is_contiguous(), "vectors must be bf16 [rows, 128]");
  const int64_t rows = q.size(0), wide = std::min<int64_t>(rows, 32768);
  auto out = at::empty(q.sizes(), q.options().dtype(at::kByte)), scales = at::empty({rows, 1}, q.options().dtype(at::kFloat));
  if (!rows) return {out, scales};
  const c10::cuda::CUDAGuard guard(q.device());
  auto run = [&](int64_t first, dim3 grid) {
    rotated<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()) + first * kDim, floor,
        reinterpret_cast<uint32_t*>(out.data_ptr()) + first * (kDim / 4), scales.data_ptr<float>() + first);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  const int64_t full = rows / wide, rest = rows % wide;
  run(0, dim3(wide, full));
  if (rest) run(full * wide, dim3(rest));
  return {out, scales};
}

void fp8_pooled_keys(at::Tensor k, at::Tensor gate, at::Tensor bias, at::Tensor slots, at::Tensor ring_slots, at::Tensor cache, at::Tensor rings, double floor) {
  const int64_t rows = std::min({k.size(0), slots.size(0), ring_slots.size(0)}), pool = bias.size(0);  // k may be padded to the size of a CUDA graph
  TORCH_CHECK(bf16_rows(k, 2) && k.size(1) == kDim && bf16_rows(gate, 2) && gate.size(1) == kDim && gate.size(0) == k.size(0), "keys and gates must be bf16 [tokens, 128]");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.dim() == 2 && bias.size(1) == kDim && bias.is_contiguous() && pool <= kMaxPool, "the group bias must be fp32 [up to 8, 128]");
  for (const auto& t : {slots, ring_slots}) TORCH_CHECK(t.scalar_type() == at::kLong && t.dim() == 1 && t.is_contiguous(), "slots must be int64 [tokens]");
  TORCH_CHECK(cache.scalar_type() == at::kByte && cache.dim() == 3 && cache.size(2) == kRecord && cache.stride(0) >= cache.size(1) * kRecord, "the key cache must be uint8 [pages, keys, 132]");
  TORCH_CHECK(bf16_rows(rings, 4) && rings.size(1) == 2 && rings.size(3) == kDim && rings.stride(2) == kDim && rings.size(2) >= pool && rings.size(2) % pool == 0, "the rings must be bf16 [blocks, 2, a multiple of the group, 128]");
  if (!rows) return;
  const c10::cuda::CUDAGuard guard(k.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto *kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), *gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  auto* rp = reinterpret_cast<__nv_bfloat16*>(rings.data_ptr());
  const int64_t ring_bytes = rings.stride(0) * 2;
  pooled<<<rows, 32, 0, stream>>>(kp, gp, k.stride(0), gate.stride(0), bias.data_ptr<float>(), pool, slots.data_ptr<int64_t>(), ring_slots.data_ptr<int64_t>(), rp, ring_bytes, rings.stride(1),
      rings.size(2), cache.data_ptr<uint8_t>(), cache.stride(0), cache.size(1), floor);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  remember<<<rows, 32, 0, stream>>>(kp, gp, k.stride(0), gate.stride(0), rows, ring_slots.data_ptr<int64_t>(), rp, ring_bytes, rings.stride(1), rings.size(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitqk
