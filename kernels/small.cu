// SPDX-License-Identifier: Apache-2.0
// Small batches (1..16 rows): all matrices of a layer that read the same input run as ONE launch.
//
// Work is cut into (128 outputs) x (a slice of the inputs). The slices are chosen so the launch fills the card
// whatever the shape of the matrices; a second launch adds the slices and undoes the output rotation.
// Warps never wait for each other: each owns 16 outputs and streams its tiles through its own small buffer (codec.cuh: stream_quads).
#include "layer.cuh"

namespace fitqk {

template <bool FEW>
__device__ __forceinline__ void step(int (&top)[4], int (&bot)[4], const uint4& x, const uint4& y, const uint4& u, const uint4& v) {
  if constexpr (FEW) {
    mma_few(top, u.x, v.x, u.y, v.y, x.x, x.y);
    mma_few(top, u.z, v.z, u.w, v.w, x.z, x.w);
  } else {
    mma(top, x.x, y.x, x.y, y.y, u.x, u.y);
    mma(bot, x.x, y.x, x.y, y.y, v.x, v.y);
    mma(top, x.z, y.z, x.w, y.w, u.z, u.w);
    mma(bot, x.z, y.z, x.w, y.w, v.z, v.w);
  }
}

template <int C, bool FEW>
__device__ __forceinline__ void run(const Mat& M, const int8_t* a, int rows, int tile_n, int q0, int q1, int lane, WarpBuffer& buf, int (&top)[4], int (&bot)[4]) {
  const int quads = (M.k + 63) >> 6;
  const InputRows in(a, rows, quads * 64, lane);
  const uint4 zero = make_uint4(0, 0, 0, 0);
  if constexpr (C == PLAIN8) {  // [16 outputs][quad][output][lane column] uint4: a warp reads one run of 1,024 bytes per quad
    const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * 64 + lane;
    for (int q = q0; q < q1; ++q) {
      const uint4 b = w[64 * q], c = w[64 * q + 32], x = in.r0 ? in.p0[4 * q] : zero;
      step<FEW>(top, bot, x, !FEW && in.r1 ? in.p1[4 * q] : zero, b, c);
    }
  } else {
    const Step<C> t(lane), b(32 + lane);
    uint32_t m0, m1;
    Step<C>::masks(lane, m0, m1);  // the same for both steps: 32+l and l agree modulo 8
    const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * Spec<C>::words;
    stream_quads<C>(buf, w, q0, q1, lane, [&](int q, const uint4* p) {
      const auto r = t.load(p), s = b.load(p);
      const uint4 x = in.r0 ? in.p0[4 * q] : zero;
#define FITQK_D(S, R) make_uint4(S.decode(R.hi.x, R.lo.x, R.f0.x, R.f1.x, m0, m1), S.decode(R.hi.y, R.lo.y, R.f0.y, R.f1.y, m0, m1), \
                                 S.decode(R.hi.z, R.lo.z, R.f0.z, R.f1.z, m0, m1), S.decode(R.hi.w, R.lo.w, R.f0.w, R.f1.w, m0, m1))
      step<FEW>(top, bot, x, !FEW && in.r1 ? in.p1[4 * q] : zero, FITQK_D(t, r), FITQK_D(b, s));
#undef FITQK_D
    });
  }
}

// partial: [slice][row][width] int32
template <bool FEW>
__global__ void __launch_bounds__(32 * kWarps, 4) multiply(Layer L, const int8_t* a, int* partial) {
  const int block = blockIdx.x / L.slices, slice = blockIdx.x % L.slices;
  const Mat& M = find(L, block);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile_n = (block - M.block0) * (kCols / 16) + warp;
  if (tile_n * 16 >= M.n) return;
  const int steps = (M.k + 63) >> 6;
  const int s0 = int64_t(steps) * slice / L.slices, s1 = int64_t(steps) * (slice + 1) / L.slices;
  __shared__ WarpBuffer bufs[kWarps];
  int top[4] = {}, bot[4] = {};
  switch (M.code) {
    case T2: run<T2, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T2P5: run<T2P5, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T3: run<T3, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T3P5: run<T3P5, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T4: run<T4, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T5: run<T5, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    case T6: run<T6, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot); break;
    default: run<PLAIN8, FEW>(M, a, L.rows, tile_n, s0, s1, lane, bufs[warp], top, bot);
  }
  const int g = lane >> 2, c = (lane & 3) * 2;
  int* out = partial + int64_t(slice) * L.rows * L.width + M.out0 + tile_n * 16;
  if constexpr (FEW) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (c + (i & 1) < L.rows) out[int64_t(c + (i & 1)) * L.width + g + 8 * (i >> 1)] = top[i];
    return;
  }
  for (int h = 0; h < 2; ++h) {
    const int row = g + 8 * h;
    if (row >= L.rows) break;
    *reinterpret_cast<int2*>(out + int64_t(row) * L.width + c) = make_int2(top[2 * h], top[2 * h + 1]);
    *reinterpret_cast<int2*>(out + int64_t(row) * L.width + 8 + c) = make_int2(bot[2 * h], bot[2 * h + 1]);
  }
}

// One warp per (row, 128 outputs): add slices, scale, undo the output rotation, store.
__global__ void __launch_bounds__(32 * kWarps) finish(Layer L, const int* partial, const float* amax, const int* asum, __nv_bfloat16* out) {
  const int lane = threadIdx.x & 31;
  const int64_t job = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  const int row = job % L.rows, block = job / L.rows;
  if (block >= L.blocks) return;
  const Mat& M = find(L, block);
  const int col = (block - M.block0) * kCols, at = M.out0 + col, c256 = centre256(M.code);
  float v[4];
  const float scale = amax[row] * (1.0f / 127.0f) * M.unit * (1.0f / 256.0f);
  const int64_t offset = int64_t(c256) * asum[row];
  // No branches around the reads, so that all of them are under way at once: for one row, waiting for memory is most of this kernel.
  int sum[4] = {}, c[4];
  float s_row[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    c[i] = min(lane + 32 * i, M.n - col - 1);  // past the end: any valid place, the value is dropped below
    s_row[i] = __half2float(M.s_row[col + c[i]]);
  }
  const int* p = partial + int64_t(row) * L.width + at;
  const int64_t step = int64_t(L.rows) * L.width;
#pragma unroll 4
  for (int s = 0; s < L.slices; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] += p[s * step + c[i]];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = col + lane + 32 * i < M.n ? float(256 * int64_t(sum[i]) - offset) * scale * s_row[i] : 0.0f;
  rotate_store(M, v, col, lane, out + int64_t(row) * L.width);
}

at::Tensor small_batch(Layer L, const Converted& in, int64_t slices) {
  if (slices <= 0) slices = std::max<int64_t>(1, (450 + L.blocks - 1) / L.blocks);  // about 4 blocks per SM
  L.slices = std::min<int64_t>({slices, 32, std::max<int64_t>(1, (L.m[0].k + 63) / 128)});
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto partial = at::empty({L.slices, L.rows, L.width}, in.a.options().dtype(at::kInt));
  auto out = at::empty({L.rows, L.width}, in.a.options().dtype(at::kBFloat16));
  if (L.rows <= 8) multiply<true><<<L.blocks * L.slices, 32 * kWarps, 0, stream>>>(L, in.a.data_ptr<int8_t>(), partial.data_ptr<int>());
  else multiply<false><<<L.blocks * L.slices, 32 * kWarps, 0, stream>>>(L, in.a.data_ptr<int8_t>(), partial.data_ptr<int>());
  finish<<<(L.blocks * L.rows + kWarps - 1) / kWarps, 32 * kWarps, 0, stream>>>(L, partial.data_ptr<int>(), in.amax.data_ptr<float>(), in.asum.data_ptr<int>(),
                                                                          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace fitqk
