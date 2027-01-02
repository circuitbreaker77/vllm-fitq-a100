// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// Activations -> int8: signs, Hadamard blocks, one scale per row (FORMAT.md 1.0, 9.2) or per 128 inputs (2.0, 4), written in quad layout.
//
// One block per row; the whole row lives in shared memory (up to 40,960 inputs = 160 KiB of the A100's 163), so it is
// transformed once. Warps do 128-point transforms with shuffles, then threads finish the larger block sizes in place.
// The fused route+convert idea follows open-source FITQ recipes and mattbelli's Apache-2.0 FITQ kernels; this
// implementation is independent and no code was copied.
#include "layer.cuh"
#include <algorithm>

namespace fitqk {

constexpr int kThreads = 512;

template <int R> __device__ __forceinline__ void butterfly(float (&v)[R]) {
#pragma unroll
  for (int d = 1; d < R; d <<= 1)
#pragma unroll
    for (int i = 0; i < R; ++i)
      if (!(i & d)) { const float x = v[i], y = v[i | d]; v[i] = x + y; v[i | d] = x - y; }
}

// Blocks of 128*R inputs: every thread owns one of the 128 columns of a block at a time.
template <int R> __device__ __forceinline__ void widen(float* s, int k, int tid) {
  const int span = 128 * R;
  for (int j = tid; j < k / R; j += kThreads) {
    float* p = s + (j / 128) * span + (j & 127);
    float v[R];
#pragma unroll
    for (int i = 0; i < R; ++i) v[i] = p[128 * i];
    butterfly<R>(v);
#pragma unroll
    for (int i = 0; i < R; ++i) p[128 * i] = v[i];
  }
}

// Blocks above 4,096: one more doubling, from `half` to 2 * half inputs.
__device__ __forceinline__ void double_block(float* s, int k, int half, int tid) {
  for (int j = tid; j < k / 2; j += kThreads) {
    float* p = s + (j / half) * 2 * half + (j & (half - 1));
    const float x = p[0], y = p[half];
    p[0] = x + y;
    p[half] = x - y;
  }
}

// FITQ 2.0 with rotation blocks of at most 128: a warp takes a block of 128 inputs from memory to int8 in registers, with no shared
// memory and no barrier. Lane l holds the four inputs c..c+3, c = 64*(l>>4) + 16*(l&3) + 4*((l>>2)&3), which are the ones it
// has to write as one word of the quad layout (see convert_block), so nothing moves after the transform. The butterfly stages
// run in the order of the position bits (0, 1 in registers; 2, 3, 4, 5, 6 = lane bits 2, 3, 0, 1, 4), as in the generic path:
// the results are identical. Warp w takes the blocks w, w + 16, ...; the sums of its blocks are added in that order.
constexpr int kUnroll = 3, kRegThreads = 512;

__global__ void __launch_bounds__(kRegThreads) convert_regs(const __nv_bfloat16* x, const uint32_t* signs, int k, int rot, int8_t* a, float* amax, int* asum) {
  __shared__ float parts[kRegThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x, nb = k / 128;
  const int c = 64 * (lane >> 4) + 16 * (lane & 3) + 4 * ((lane >> 2) & 3);
  const uint2* in = reinterpret_cast<const uint2*>(x + int64_t(row) * k + c);
  uint32_t* out = reinterpret_cast<uint32_t*>(a + int64_t(row) * k);
  float* scales = amax + int64_t(row) * nb;
  float norm = 1;
  for (int d = 1; d < rot; d <<= 1) norm *= 0.70710678118654752f;
  float total = 0;
  for (int b0 = warp; b0 < nb; b0 += (kRegThreads / 32) * kUnroll) {
    float v[kUnroll][4];
    uint2 u[kUnroll];
    uint32_t g[kUnroll];
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) { u[j] = make_uint2(0, 0); g[j] = 0; }
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const int b = b0 + j * (kRegThreads / 32);
      if (b < nb) {
        u[j] = in[b * 32];  // 128 inputs = 256 bytes = 32 lanes x 8 bytes
        g[j] = signs ? signs[b * 4 + (c >> 5)] >> (c & 31) : 0u;
      }
    }
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      v[j][0] = __fmul_rn(__uint_as_float((u[j].x << 16) ^ (g[j] << 31)), norm);
      v[j][1] = __fmul_rn(__uint_as_float((u[j].x & 0xffff0000u) ^ ((g[j] & 2u) << 30)), norm);
      v[j][2] = __fmul_rn(__uint_as_float((u[j].y << 16) ^ ((g[j] & 4u) << 29)), norm);
      v[j][3] = __fmul_rn(__uint_as_float((u[j].y & 0xffff0000u) ^ ((g[j] & 8u) << 28)), norm);
      if (rot >= 2) { float p = v[j][0], q = v[j][1]; v[j][0] = p + q; v[j][1] = p - q; p = v[j][2]; q = v[j][3]; v[j][2] = p + q; v[j][3] = p - q; }
      if (rot >= 4) { float p = v[j][0], q = v[j][2]; v[j][0] = p + q; v[j][2] = p - q; p = v[j][1]; q = v[j][3]; v[j][1] = p + q; v[j][3] = p - q; }
    }
#pragma unroll
    for (int d : {4, 8, 1, 2, 16}) {
      if (rot < 8 * (d == 4 ? 1 : d == 8 ? 2 : d == 1 ? 4 : d == 2 ? 8 : 16)) break;
#pragma unroll
      for (int j = 0; j < kUnroll; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float o = __shfl_xor_sync(~0u, v[j][i], d);
          v[j][i] = lane & d ? o - v[j][i] : v[j][i] + o;
        }
    }
    float peak[kUnroll];
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) peak[j] = fmaxf(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])), fmaxf(fabsf(v[j][2]), fabsf(v[j][3])));
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) peak[j] = fmaxf(peak[j], __shfl_xor_sync(~0u, peak[j], d));
    int sum[kUnroll];
    float scale[kUnroll];
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const float pk = fmaxf(peak[j], 1e-8f), inverse = 127.0f / pk;
      scale[j] = pk / 127.0f;
      uint32_t p = 0;
      sum[j] = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int t = max(-127, min(127, __float2int_rn(v[j][i] * inverse)));
        sum[j] += t;
        p |= (uint32_t(t) & 255u) << (8 * i);
      }
      const int b = b0 + j * (kRegThreads / 32);
      if (b < nb) {
        out[32 * b + lane] = p;
        if (!lane) scales[b] = scale[j];
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) sum[j] += __shfl_xor_sync(~0u, sum[j], d);
#pragma unroll
    for (int j = 0; j < kUnroll; ++j)
      if (b0 + j * (kRegThreads / 32) < nb) total += float(sum[j]) * scale[j];
  }
  if (!lane) parts[warp] = total;
  __syncthreads();
  if (!tid) {
    float s = parts[0];
    for (int i = 1; i < kRegThreads / 32; ++i) s += parts[i];
    asum[row] = __float_as_int(s);
  }
}

// FITQ 1.0 conversion of one row. THREADS may be 512 (the standalone kernel) or 1024 (fused route+convert);
// the result is bit-identical: the peak is a max, the sum is an exact integer, and every output element is
// computed independently from the same shared-memory transform.
template <int R, int THREADS>
__device__ __forceinline__ void widen_v1(float* s, int k, int tid) {
  const int span = 128 * R;
  for (int j = tid; j < k / R; j += THREADS) {
    float* p = s + (j / 128) * span + (j & 127);
    float v[R];
#pragma unroll
    for (int i = 0; i < R; ++i) v[i] = p[128 * i];
    butterfly<R>(v);
#pragma unroll
    for (int i = 0; i < R; ++i) p[128 * i] = v[i];
  }
}

template <int THREADS>
__device__ __forceinline__ void double_block_v1(float* s, int k, int half, int tid) {
  for (int j = tid; j < k / 2; j += THREADS) {
    float* p = s + (j / half) * 2 * half + (j & (half - 1));
    const float x = p[0], y = p[half];
    p[0] = x + y;
    p[half] = x - y;
  }
}

template <int THREADS>
__device__ __forceinline__ void convert_row_v1(const __nv_bfloat16* xrow, const uint32_t* signs, int k, int rot,
                                                int8_t* arow, float* amaxrow, int* asumrow, float* s, int tid) {
  __shared__ float peaks_t[THREADS / 32];
  __shared__ int sums_t[THREADS / 32];
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t* in = reinterpret_cast<const uint32_t*>(xrow);
  float norm = 1;
  for (int d = 1; d < rot; d <<= 1) norm *= 0.70710678118654752f;
  const int padded = (k + 63) & ~63;
  float peak = 0;
  for (int b = warp * 128; b < padded; b += THREADS * 4) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int c = b + 32 * i + 2 * lane;
      const uint32_t u = c < k ? in[c >> 1] : 0u, g = signs && c < k ? signs[c >> 5] >> (c & 31) : 0u;
      v[i] = __uint_as_float((u << 16) ^ (g << 31)) * norm;
      v[i + 1] = __uint_as_float((u & 0xffff0000u) ^ ((g & 2u) << 30)) * norm;
    }
#pragma unroll
    for (int i = 0; i < 4; i += 2)
      if (rot >= 2) { const float p = v[i], q = v[i + 1]; v[i] = p + q; v[i + 1] = p - q; }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      if (rot < 4 * d) break;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(~0u, v[i], d);
        v[i] = lane & d ? o - v[i] : v[i] + o;
      }
    }
    if (rot >= 128)
#pragma unroll
      for (int i = 0; i < 2; ++i) { const float p = v[i], q = v[i + 2]; v[i] = p + q; v[i + 2] = p - q; }
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int c = b + 32 * i + 2 * lane;
      if (c < padded) *reinterpret_cast<float2*>(s + c) = make_float2(v[i], v[i + 1]);
    }
  }
  __syncthreads();
  if (rot > 128) {
    switch (rot) {
      case 256: widen_v1<2, THREADS>(s, k, tid); break;
      case 512: widen_v1<4, THREADS>(s, k, tid); break;
      case 1024: widen_v1<8, THREADS>(s, k, tid); break;
      case 2048: widen_v1<16, THREADS>(s, k, tid); break;
      default: widen_v1<32, THREADS>(s, k, tid);
    }
    __syncthreads();
    for (int half = 4096; half < rot; half *= 2) {
      double_block_v1<THREADS>(s, k, half, tid);
      __syncthreads();
    }
  }
  for (int c = tid * 4; c < k; c += THREADS * 4) {
    const float4 v = *reinterpret_cast<const float4*>(s + c);
    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  if (!lane) peaks_t[warp] = peak;
  __syncthreads();
  for (int i = 0; i < THREADS / 32; ++i) peak = fmaxf(peak, peaks_t[i]);
  peak = fmaxf(peak, 1e-8f);
  const float scale = 127.0f / peak;
  int sum = 0;
  uint32_t* out = reinterpret_cast<uint32_t*>(arow);
  for (int w = tid; w < padded / 4; w += THREADS) {
    const int c = (w & ~15) * 4 + (w & 3) * 16 + ((w >> 2) & 3) * 4;
    const float4 v = *reinterpret_cast<const float4*>(s + c);
    const int q[4] = {__float2int_rn(v.x * scale), __float2int_rn(v.y * scale), __float2int_rn(v.z * scale), __float2int_rn(v.w * scale)};
    uint32_t p = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = max(-127, min(127, q[i]));
      sum += t;
      p |= (uint32_t(t) & 255u) << (8 * i);
    }
    out[w] = p;
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  if (!lane) sums_t[warp] = sum;
  __syncthreads();
  if (!tid) {
    for (int i = 1; i < THREADS / 32; ++i) sum += sums_t[i];
    *amaxrow = peak;
    *asumrow = sum;
  }
}

template <bool B>
__global__ void __launch_bounds__(kThreads) convert(const __nv_bfloat16* x, const uint32_t* signs, int k, int rot, int8_t* a, float* amax, int* asum) {
  extern __shared__ __align__(16) float s[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
  const int padded = (k + 63) & ~63;
  if constexpr (!B) {
    convert_row_v1<kThreads>(x + int64_t(row) * k, signs, k, rot, a + int64_t(row) * padded, amax + row, asum + row, s, tid);
    return;
  } else {
    __shared__ float parts[kThreads / 32];
    const uint32_t* in = reinterpret_cast<const uint32_t*>(x + int64_t(row) * k);
    float norm = 1;
    for (int d = 1; d < rot; d <<= 1) norm *= 0.70710678118654752f;
    for (int b = warp * 128; b < padded; b += kThreads * 4) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int c = b + 32 * i + 2 * lane;
        const uint32_t u = c < k ? in[c >> 1] : 0u, g = signs && c < k ? signs[c >> 5] >> (c & 31) : 0u;
        v[i] = __uint_as_float((u << 16) ^ (g << 31)) * norm;
        v[i + 1] = __uint_as_float((u & 0xffff0000u) ^ ((g & 2u) << 30)) * norm;
      }
#pragma unroll
      for (int i = 0; i < 4; i += 2)
        if (rot >= 2) { const float p = v[i], q = v[i + 1]; v[i] = p + q; v[i + 1] = p - q; }
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        if (rot < 4 * d) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float o = __shfl_xor_sync(~0u, v[i], d);
          v[i] = lane & d ? o - v[i] : v[i] + o;
        }
      }
      if (rot >= 128)
#pragma unroll
        for (int i = 0; i < 2; ++i) { const float p = v[i], q = v[i + 2]; v[i] = p + q; v[i + 2] = p - q; }
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int c = b + 32 * i + 2 * lane;
        if (c < padded) *reinterpret_cast<float2*>(s + c) = make_float2(v[i], v[i + 1]);
      }
    }
    __syncthreads();
    if (rot > 128) {
      switch (rot) {
        case 256: widen<2>(s, k, tid); break;
        case 512: widen<4>(s, k, tid); break;
        case 1024: widen<8>(s, k, tid); break;
        case 2048: widen<16>(s, k, tid); break;
        default: widen<32>(s, k, tid);
      }
      __syncthreads();
      for (int half = 4096; half < rot; half *= 2) {
        double_block(s, k, half, tid);
        __syncthreads();
      }
    }
    float sum = 0;
    for (int b = warp; b < padded / 128; b += kThreads / 32)
      sum += convert_block(s, b, lane, reinterpret_cast<uint32_t*>(a + int64_t(row) * padded), amax + int64_t(row) * (padded / 128));
    if (!lane) parts[warp] = sum;
    __syncthreads();
    if (!tid) {
      for (int i = 1; i < kThreads / 32; ++i) sum += parts[i];
      asum[row] = __float_as_int(sum);
    }
    return;
  }
}

// One launch for routing and FITQ 1.0 input conversion: block 0 routes, blocks 1..rows convert one row each.
// Route and conversion are independent; running them in one launch saves a launch and lets them overlap.
__global__ void __launch_bounds__(kRouteThreads) route_convert_v1(Pairs P, const __nv_bfloat16* x, const uint32_t* signs,
                                                                    int k, int rot, int8_t* a, float* amax, int* asum) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int padded = (k + 63) & ~63;
  if (blockIdx.x == 0) {
    int* count = reinterpret_cast<int*>(smem);
    int* next = count + kRouteThreads;
    int* scratch = next + kRouteThreads;
    route_pairs(P, count, next, scratch);
  } else {
    const int row = blockIdx.x - 1;
    convert_row_v1<kRouteThreads>(x + int64_t(row) * k, signs, k, rot, a + int64_t(row) * padded, amax + row, asum + row,
                                  reinterpret_cast<float*>(smem), threadIdx.x);
  }
}

void convert_input_into(const at::Tensor& x, const at::Tensor& signs, int64_t rot, bool blocks, int8_t* a, float* amax, int* asum) {
  const int64_t rows = x.size(0), k = x.size(1), padded = (k + 63) / 64 * 64;
  TORCH_CHECK(k % 16 == 0 && k <= 40960, "inputs must be a multiple of 16, at most 40960 wide");
  TORCH_CHECK(rot >= 1 && rot <= 32768 && (rot & (rot - 1)) == 0 && k % rot == 0 && (rot == 1 || signs.numel() * 32 >= k), "bad input rotation");
  TORCH_CHECK(!blocks || k % 128 == 0, "activation blocks need a multiple of 128 inputs");
  if (!rows) return;
  const size_t smem = padded * 4;
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* sp = rot > 1 ? static_cast<const uint32_t*>(signs.data_ptr()) : nullptr;
  if (blocks && rot <= 128) {
    convert_regs<<<rows, kRegThreads, 0, at::cuda::getCurrentCUDAStream()>>>(xp, sp, k, rot, a, amax, asum);
  } else if (blocks) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(convert<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(40960 * 4)));
    convert<true><<<rows, kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(xp, sp, k, rot, a, amax, asum);
  } else {
    C10_CUDA_CHECK(cudaFuncSetAttribute(convert<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(40960 * 4)));
    convert<false><<<rows, kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(xp, sp, k, rot, a, amax, asum);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void route_and_convert(const Pairs& P, const at::Tensor& x, const at::Tensor& signs, int64_t rot, int8_t* a, float* amax, int* asum) {
  const int64_t rows = x.size(0), k = x.size(1), padded = (k + 63) / 64 * 64;
  TORCH_CHECK(k % 16 == 0 && k <= 40960, "inputs must be a multiple of 16, at most 40960 wide");
  TORCH_CHECK(rot >= 1 && rot <= 32768 && (rot & (rot - 1)) == 0 && k % rot == 0 && (rot == 1 || signs.numel() * 32 >= k), "bad input rotation");
  if (!rows) return;
  const size_t route_smem = size_t(2 * kRouteThreads + 32) * sizeof(int);
  const size_t smem = std::max<size_t>(size_t(padded) * 4, route_smem);
  C10_CUDA_CHECK(cudaFuncSetAttribute(route_convert_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, int(40960 * 4)));
  route_convert_v1<<<rows + 1, kRouteThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
      P, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), rot > 1 ? static_cast<const uint32_t*>(signs.data_ptr()) : nullptr,
      k, rot, a, amax, asum);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Converted convert_input(const at::Tensor& x, const at::Tensor& signs, int64_t rot, bool blocks) {
  const int64_t rows = x.size(0), k = x.size(1), padded = (k + 63) / 64 * 64;
  TORCH_CHECK(k % 16 == 0 && k <= 40960, "inputs must be a multiple of 16, at most 40960 wide");
  TORCH_CHECK(rot >= 1 && rot <= 32768 && (rot & (rot - 1)) == 0 && k % rot == 0 && (rot == 1 || signs.numel() * 32 >= k), "bad input rotation");
  TORCH_CHECK(!blocks || k % 128 == 0, "activation blocks need a multiple of 128 inputs");
  Converted c{at::empty({rows, padded}, x.options().dtype(at::kChar)), at::empty({blocks ? rows * (k / 128) : rows}, x.options().dtype(at::kFloat)), at::empty({rows}, x.options().dtype(at::kInt))};
  convert_input_into(x, signs, rot, blocks, c.a.data_ptr<int8_t>(), c.amax.data_ptr<float>(), c.asum.data_ptr<int>());
  return c;
}
}  // namespace fitqk
