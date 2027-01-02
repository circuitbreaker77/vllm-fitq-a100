// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// What every kernel shares: a layer as a list of matrices, the tensor-core step, and the end of the calculation.
#pragma once
#include "codec.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fitqk {

constexpr int kMaxMats = 4, kWarps = 8, kCols = 128;

struct Mat {
  const void* w;
  const void* s_row;  // see row_scale
  const uint32_t* signs;
  float unit;
  int code, n, k, rot_out, block0, blocks, out0;
  bool masked;  // some outputs are always 0. Their bits (1 = off) follow the signs
};
struct Layer {
  Mat m[kMaxMats];
  int count, blocks, slices, rows, width;
  int parts;  // activation scales per row
};

__device__ __forceinline__ const Mat& find(const Layer& L, int block) {
  int i = 0;
  while (i + 1 < L.count && block >= L.m[i + 1].block0) ++i;
  return L.m[i];
}

__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The same step with the weights as the 16-row side, for up to 8 input rows: 16 outputs x 8 rows in one instruction instead
// of two. The lane layout of both operands is unchanged: u, v = weights of outputs g and g+8, x = input row g (g = lane/4).
// Result: d[0..1] = output g, rows 2*(lane&3) and +1; d[2..3] = output g+8.
__device__ __forceinline__ void mma_few(int (&d)[4], uint32_t u0, uint32_t v0, uint32_t u1, uint32_t v1, uint32_t x0, uint32_t x1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(u0), "r"(v0), "r"(u1), "r"(v1), "r"(x0), "r"(x1));
}

// The scale of output i, as the file stores it: fp16 in FITQ 1.0, fp32 in 2.0 (B).
template <bool B> __device__ __forceinline__ float row_scale(const void* s_row, int64_t i) {
  if constexpr (B) return static_cast<const float*>(s_row)[i];
  else return __half2float(static_cast<const __half*>(s_row)[i]);
}

// FITQ 2.0: every 128 inputs have their own activation scale (FORMAT.md 2.0, section 4). A block's products are summed as integers, then its scale is
// applied and the blocks are added in fp32. A block's sum stays below 128 * 127 * 255 < 2^22, so the tensor cores can add onto the bits of the float
// 1.5 * 2^23: the result is that float plus the sum. This replaces the conversion instruction, which runs at a quarter of the speed of an addition.
constexpr int kBlockQuads = 2;
constexpr int kFloatBits = 0x4B400000;
constexpr float kFloatBase = 12582912.0f;

// The running sums of one tensor-core result. B = false (FITQ 1.0, one scale per row): plain integers until the end.
template <bool B> struct Sums {
  int d[4];
  float f[4];
  // Call this before use. Initial values written at the members do not work: nvcc 13.2 applied them only to the first element of a nested array.
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < 4; ++i) { d[i] = B ? kFloatBits : 0; f[i] = 0; }
  }
  // End of a block: x and y are the scales of the two input rows. FEW: the rows alternate, otherwise they come in pairs.
  template <bool FEW> __device__ __forceinline__ void close(float x, float y) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f[i] += (__int_as_float(d[i]) - kFloatBase) * ((FEW ? i & 1 : i >> 1) ? y : x);
      d[i] = kFloatBits;
    }
  }
  __device__ __forceinline__ int bits(int i) const { return B ? __float_as_int(f[i]) : d[i]; }  // what is stored between two launches
};

template <bool B> __device__ __forceinline__ int add_sums(int a, int b) {
  if constexpr (B) return __float_as_int(__int_as_float(a) + __int_as_float(b));
  else return a + b;
}

// From sums to outputs, still rotated: takes off the centre of the code and applies the scales. `peak` and `sum` are convert_input's for this row;
// with B, the scales are already in the sums and `sum` holds a float.
template <bool B> struct Epilogue {
  float scale, shift;
  int64_t offset;
  __device__ __forceinline__ Epilogue(int code, float unit, float peak, int sum) {
    const int c256 = centre256(code);
    if constexpr (B) {
      scale = unit;
      shift = c256 * (1.0f / 256.0f) * __int_as_float(sum);
      offset = 0;
    } else {
      scale = peak * (1.0f / 127.0f) * unit * (1.0f / 256.0f);
      shift = 0;
      offset = int64_t(c256) * sum;
    }
  }
  __device__ __forceinline__ float operator()(int bits, float s_row) const {
    if constexpr (B) return (__int_as_float(bits) - shift) * scale * s_row;
    else return float(256 * int64_t(bits) - offset) * scale * s_row;
  }
};

// The A operand of one lane for a quad: inputs c, 16+c, 32+c, 48+c with c = 4*(lane&3). convert_input() stores each group of
// 64 inputs transposed the same way as the weights, so this is one 16-byte load per row.
struct InputRows {
  const uint4* p0;
  const uint4* p1;
  bool r0, r1;
  __device__ __forceinline__ InputRows(const int8_t* a, int rows, int stride, int lane) {
    const int g = lane >> 2;
    r0 = g < rows;
    r1 = g + 8 < rows;
    p0 = reinterpret_cast<const uint4*>(a + int64_t(g) * stride) + (lane & 3);
    p1 = reinterpret_cast<const uint4*>(a + int64_t(g + 8) * stride) + (lane & 3);
  }
};

// Undo an output rotation over 128 values held by one warp (4 per lane: value lane + 32*i).
__device__ __forceinline__ void unrotate128(float (&v)[4], int rot, int lane) {
  float norm = 1;
  for (int d = 1; d < 32 && d < rot; d <<= 1) {
    norm *= 0.70710678118654752f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(~0u, v[i], d);
      v[i] = lane & d ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int d = 1; d < 4; d <<= 1) {
    if (32 * d >= rot) break;
    norm *= 0.70710678118654752f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (!(i & d)) { const float x = v[i], y = v[i | d]; v[i] = x + y; v[i | d] = x - y; }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= norm;
}

// Undo the rotation of 128 outputs of a matrix, apply its signs, store.
__device__ __forceinline__ void rotate_store(const Mat& M, float (&v)[4], int col, int lane, __nv_bfloat16* out) {
  unrotate128(v, M.rot_out, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = col + lane + 32 * i;
    if (c >= M.n) continue;
    float y = v[i];
    if (M.rot_out > 1 && (M.signs[c >> 5] >> (c & 31)) & 1) y = -y;
    if (M.masked && (M.signs[(M.n + c) >> 5] >> (c & 31)) & 1) y = 0.0f;
    out[M.out0 + c] = __float2bfloat16_rn(y);
  }
}

// 128 finished activations, held by one warp, to int8 in quad layout; s = the row, w = the row's words. Returns the block's sum times its scale.
__device__ __forceinline__ float convert_block(const float* s, int block, int lane, uint32_t* out, float* scales) {
  const int w = 32 * block + lane, c = (w & ~15) * 4 + (w & 3) * 16 + ((w >> 2) & 3) * 4;
  const float4 v = *reinterpret_cast<const float4*>(s + c);
  float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  peak = fmaxf(peak, 1e-8f);
  const float inverse = 127.0f / peak, scale = peak / 127.0f, x[4] = {v.x, v.y, v.z, v.w};
  uint32_t p = 0;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int t = max(-127, min(127, __float2int_rn(x[i] * inverse)));
    sum += t;
    p |= (uint32_t(t) & 255u) << (8 * i);
  }
  out[w] = p;
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  if (!lane) scales[block] = scale;
  return float(sum) * scale;
}

// amax: the largest value of each row; with blocks, the scale of each block [rows, k / 128]. asum: the sum of each row; with blocks, the bits of the
// float sum of (block sum * scale).
// Routing state shared by the standalone route kernel and the fused route+convert prototype in input.cu.
struct Pairs {
  const void* ids;
  bool wide;
  int pairs, topk, experts, tile_rows, max_tiles;
  int* sorted;    // position -> pair
  int* place;     // pair -> position, -1 if its expert id is out of range
  int4* tiles;    // expert, first position, rows
  int* counts;    // [0] number of tiles
  __device__ int expert(int p) const {
    const int64_t e = wide ? static_cast<const int64_t*>(ids)[p] : static_cast<const int*>(ids)[p];
    return e >= 0 && e < experts ? int(e) : -1;
  }
};

constexpr int kRouteThreads = 1024;

// Exclusive running sum over the threads of the block; returns the total.
__device__ __forceinline__ int running_sum(int v, int& before, int* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int s = v;
  for (int d = 1; d < 32; d <<= 1) {
    const int o = __shfl_up_sync(~0u, s, d);
    if (lane >= d) s += o;
  }
  if (lane == 31) scratch[warp] = s;
  __syncthreads();
  int t = scratch[lane];  // 32 warps: every warp scans the same 32 totals
  const int own = t;
  for (int d = 1; d < 32; d <<= 1) {
    const int o = __shfl_up_sync(~0u, t, d);
    if (lane >= d) t += o;
  }
  const int total = __shfl_sync(~0u, t, 31);
  before = s - v + __shfl_sync(~0u, t - own, warp);
  __syncthreads();
  return total;
}

// The route kernel's body. count/next hold kRouteThreads ints each, scratch holds 32; a block of kRouteThreads threads must call it.
__device__ __forceinline__ void route_pairs(Pairs P, int* count, int* next, int* scratch) {
  const int tid = threadIdx.x;
  count[tid] = 0;
  __syncthreads();
  for (int p = tid; p < P.pairs; p += kRouteThreads) {
    const int e = P.expert(p);
    if (e >= 0) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  const int mine = count[tid], tiles = (mine + P.tile_rows - 1) / P.tile_rows;
  int first, tile;
  running_sum(mine, first, scratch);
  const int total = running_sum(tiles, tile, scratch);
  next[tid] = first;
  if (!tid) P.counts[0] = total;
  for (int i = 0; i < tiles; ++i) P.tiles[tile + i] = make_int4(tid, first + i * P.tile_rows, min(P.tile_rows, mine - i * P.tile_rows), 0);
  __syncthreads();
  for (int p = tid; p < P.pairs; p += kRouteThreads) {
    const int e = P.expert(p), at = e >= 0 ? atomicAdd(&next[e], 1) : -1;
    P.place[p] = at;
    if (at >= 0) P.sorted[at] = p;
  }
}


struct Converted { at::Tensor a, amax, asum; };
Converted convert_input(const at::Tensor& x, const at::Tensor& signs, int64_t rot, bool blocks);
void convert_input_into(const at::Tensor& x, const at::Tensor& signs, int64_t rot, bool blocks, int8_t* a, float* amax, int* asum);
void route_and_convert(const Pairs& P, const at::Tensor& x, const at::Tensor& signs, int64_t rot, int8_t* a, float* amax, int* asum);
at::Tensor small_batch(Layer L, const Converted& in, int64_t slices, bool blocks);
at::Tensor large_batch(Layer L, const Converted& in, bool blocks);

}  // namespace fitqk
