// SPDX-License-Identifier: Apache-2.0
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
  const __half* s_row;
  const uint32_t* signs;
  float unit;
  int code, n, k, rot_out, block0, blocks, out0;
};
struct Layer {
  Mat m[kMaxMats];
  int count, blocks, slices, rows, width;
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
    out[M.out0 + c] = __float2bfloat16_rn(y);
  }
}

struct Converted { at::Tensor a, amax, asum; };
Converted convert_input(const at::Tensor& x, const at::Tensor& signs, int64_t rot);
at::Tensor small_batch(Layer L, const Converted& in, int64_t slices);
at::Tensor large_batch(Layer L, const Converted& in);

}  // namespace fitqk
