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

template <int C, bool FEW, bool B>
__device__ __forceinline__ void run(const Mat& M, const int8_t* a, const float* scales, int rows, int parts, int tile_n, int q0, int q1, int lane, WarpBuffer& buf, Sums<B>& top, Sums<B>& bot) {
  const int quads = (M.k + 63) >> 6;
  const InputRows in(a, rows, quads * 64, lane);
  const uint4 zero = make_uint4(0, 0, 0, 0);
  // The two input rows behind a lane's four sums. Rows that do not exist: any valid place, the result is dropped.
  const int r0 = FEW ? 2 * (lane & 3) : lane >> 2, r1 = FEW ? r0 + 1 : r0 + 8;
  const float* s0 = scales + int64_t(r0 < rows ? r0 : 0) * parts;
  const float* s1 = scales + int64_t(r1 < rows ? r1 : 0) * parts;
  if constexpr (C == PLAIN8) {  // [16 outputs][quad][output][lane column] uint4: a warp reads one run of 1,024 bytes per quad
    const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * 64 + lane;
    for (int q = q0; q < q1; ++q) {
      const uint4 b = w[64 * q], c = w[64 * q + 32], x = in.r0 ? in.p0[4 * q] : zero;
      step<FEW>(top.d, bot.d, x, !FEW && in.r1 ? in.p1[4 * q] : zero, b, c);
      if constexpr (B)
        if (q & 1) {
          const float x0 = s0[q >> 1], x1 = s1[q >> 1];
          top.template close<FEW>(x0, x1);
          if constexpr (!FEW) bot.template close<FEW>(x0, x1);
        }
    }
  } else {
    const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * Spec<C>::words;
    struct Inputs { uint4 x, y; float s0, s1; };
    stream_quads<C>(buf, w, q0, q1, lane, [&](int q, auto odd) {
      Inputs i{zero, zero, 0, 0};
      if (in.r0 && q < q1) i.x = in.p0[4 * q];
      if (!FEW && in.r1 && q < q1) i.y = in.p1[4 * q];
      if constexpr (B && decltype(odd)::value)  // slices begin at even quads
        if (q < q1) { i.s0 = s0[q >> 1]; i.s1 = s1[q >> 1]; }
      return i;
    }, [&](int, const Inputs& i, const uint4& u, const uint4& v, auto odd) {
      step<FEW>(top.d, bot.d, i.x, i.y, u, v);
      if constexpr (B && decltype(odd)::value) {
        top.template close<FEW>(i.s0, i.s1);
        if constexpr (!FEW) bot.template close<FEW>(i.s0, i.s1);
      }
    });
  }
}

// partial: [slice][row][width], integers or floats (Sums::bits)
template <bool FEW, bool B>
__global__ void __launch_bounds__(32 * kWarps, B && !FEW ? 3 : 4) multiply(Layer L, const int8_t* a, const float* scales, int* partial) {
  const int block = blockIdx.x / L.slices, slice = blockIdx.x % L.slices;
  const Mat& M = find(L, block);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile_n = (block - M.block0) * (kCols / 16) + warp;
  if (tile_n * 16 >= M.n) return;
  const int unit = B ? kBlockQuads : 1, steps = ((M.k + 63) >> 6) / unit;
  const int s0 = int64_t(steps) * slice / L.slices * unit, s1 = int64_t(steps) * (slice + 1) / L.slices * unit;
  __shared__ WarpBuffer bufs[kWarps];
  Sums<B> top, bot;
  top.clear();
  bot.clear();
  with_code<B>(M.code, [&](auto code) { run<decltype(code)::value, FEW, B>(M, a, scales, L.rows, L.parts, tile_n, s0, s1, lane, bufs[warp], top, bot); });
  const int g = lane >> 2, c = (lane & 3) * 2;
  int* out = partial + int64_t(slice) * L.rows * L.width + M.out0 + tile_n * 16;
  if constexpr (FEW) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (c + (i & 1) < L.rows) out[int64_t(c + (i & 1)) * L.width + g + 8 * (i >> 1)] = top.bits(i);
    return;
  }
  for (int h = 0; h < 2; ++h) {
    const int row = g + 8 * h;
    if (row >= L.rows) break;
    *reinterpret_cast<int2*>(out + int64_t(row) * L.width + c) = make_int2(top.bits(2 * h), top.bits(2 * h + 1));
    *reinterpret_cast<int2*>(out + int64_t(row) * L.width + 8 + c) = make_int2(bot.bits(2 * h), bot.bits(2 * h + 1));
  }
}

// One warp per (row, 128 outputs): add slices, scale, undo the output rotation, store.
template <bool B>
__global__ void __launch_bounds__(32 * kWarps) finish(Layer L, const int* partial, const float* amax, const int* asum, __nv_bfloat16* out) {
  const int lane = threadIdx.x & 31;
  const int64_t job = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  const int row = job % L.rows, block = job / L.rows;
  if (block >= L.blocks) return;
  const Mat& M = find(L, block);
  const int col = (block - M.block0) * kCols, at = M.out0 + col;
  float v[4];
  const Epilogue<B> end(M.code, M.unit, B ? 0.0f : amax[row], asum[row]);
  // No branches around the reads, so that all of them are under way at once: for one row, waiting for memory is most of this kernel.
  int sum[4] = {}, c[4];
  float s_row[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    c[i] = min(lane + 32 * i, M.n - col - 1);  // past the end: any valid place, the value is dropped below
    s_row[i] = row_scale<B>(M.s_row, col + c[i]);
  }
  const int* p = partial + int64_t(row) * L.width + at;
  const int64_t step = int64_t(L.rows) * L.width;
#pragma unroll 4
  for (int s = 0; s < L.slices; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = add_sums<B>(sum[i], p[s * step + c[i]]);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = col + lane + 32 * i < M.n ? end(sum[i], s_row[i]) : 0.0f;
  rotate_store(M, v, col, lane, out + int64_t(row) * L.width);
}

at::Tensor small_batch(Layer L, const Converted& in, int64_t slices, bool blocks) {
  if (slices <= 0) slices = std::max<int64_t>(1, (450 + L.blocks - 1) / L.blocks);  // about 4 blocks per SM
  L.slices = std::min<int64_t>({slices, 32, std::max<int64_t>(1, (L.m[0].k + 63) / 128)});
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto partial = at::empty({L.slices, L.rows, L.width}, in.a.options().dtype(at::kInt));
  auto out = at::empty({L.rows, L.width}, in.a.options().dtype(at::kBFloat16));
  auto run = [&](auto b) {
    constexpr bool B = decltype(b)::value;
    if (L.rows <= 8) multiply<true, B><<<L.blocks * L.slices, 32 * kWarps, 0, stream>>>(L, in.a.data_ptr<int8_t>(), in.amax.data_ptr<float>(), partial.data_ptr<int>());
    else multiply<false, B><<<L.blocks * L.slices, 32 * kWarps, 0, stream>>>(L, in.a.data_ptr<int8_t>(), in.amax.data_ptr<float>(), partial.data_ptr<int>());
    finish<B><<<(L.blocks * L.rows + kWarps - 1) / kWarps, 32 * kWarps, 0, stream>>>(L, partial.data_ptr<int>(), in.amax.data_ptr<float>(), in.asum.data_ptr<int>(),
                                                                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  };
  blocks ? run(std::true_type{}) : run(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace fitqk
