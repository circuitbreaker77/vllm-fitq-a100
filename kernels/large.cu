// SPDX-License-Identifier: Apache-2.0
// Large batches (prompt reading): 128*W outputs x ROWS input rows per block.
//
// Decoding a weight costs more than multiplying it once, so each warp decodes its 16*W outputs a single time and uses them
// for every row of the block. Every warp reads every row from shared memory, so a larger W means fewer of those reads. Only one or two blocks fit on an SM, so nothing else hides the memory latency: rows and
// weights are both brought into shared memory kDepth-1 quads ahead of use.
#include "layer.cuh"

#include <algorithm>

namespace fitqk {

#ifndef FITQK_DEPTH
#define FITQK_DEPTH 3
#endif
constexpr int kDepth = FITQK_DEPTH;

__device__ __forceinline__ void fetch16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void fetch4(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 4 : 0) : "memory");
}
template <int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

template <int ROWS, int W, bool B>
constexpr size_t shared_bytes() { const size_t in = B ? 2 * (ROWS * 132 + kWarps * W * 2 * 64 * 16) : kDepth * (ROWS * 64 + kWarps * W * 64 * 16), y = (ROWS > 64 ? 64 : ROWS) * kCols * W * 4; return in > y ? in : y; }

template <int ROWS, int W, bool B>
__global__ void __launch_bounds__(32 * kWarps) wide(Layer L, const int8_t* a, const float* amax, const int* asum, __nv_bfloat16* out) {
  constexpr int G = ROWS / 16;
  union Shared {
    struct { uint4 a[kDepth][ROWS][4], w[kDepth][kWarps][W][64]; } in;
    struct { uint4 w[2][kWarps][W][2][64], a[2][ROWS][2][4]; float s[2][ROWS]; } two;  // FITQ 2.0: 2 x 128 inputs
    float y[ROWS > 64 ? 64 : ROWS][W][kCols];
  };
  extern __shared__ __align__(16) unsigned char shared[];
  Shared& sh = *reinterpret_cast<Shared*>(shared);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x, r0 = blockIdx.y * ROWS;
  const Mat& M = find(L, block);
  const int col = (block - M.block0) * kCols * W, tile_n = col / 16 + warp, quads = (M.k + 63) >> 6;  // its W tiles are 8 apart
  const int64_t stride = quads * 4;
  const uint4* rows = reinterpret_cast<const uint4*>(a) + int64_t(r0) * stride;
  Sums<B> acc[W][G][2];
#pragma unroll
  for (int j = 0; j < W; ++j)
#pragma unroll
    for (int g = 0; g < G; ++g) { acc[j][g][0].clear(); acc[j][g][1].clear(); }

  // FITQ 2.0: 128 inputs at a time. Decode their weights once, then finish them for one group of 16 rows after the other, so that integer sums exist
  // for one group only. With those of all rows alive next to the float sums, the widest shape would not fit into a thread's registers.
  auto by_block = [&](auto tag) {
    constexpr int C = decltype(tag)::value, WORDS = C == PLAIN8 ? 64 : Spec<C == PLAIN8 ? int(T4) : C>::words;
    const Step<C == PLAIN8 ? int(T4) : C> t(lane);
    uint32_t m0 = 0, m1 = 0;
    if constexpr (C != PLAIN8) Step<C>::masks(lane, m0, m1);
    const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * WORDS;
    const int blocks = quads / kBlockQuads;
    auto fetch = [&](int b) {
      const int buf = b & 1;
#pragma unroll
      for (int i = 0; i < ROWS * 8; i += 32 * kWarps) {  // 128 bytes of a row: 2 quads of 4 columns
        const int e = i + tid, r = e >> 3;
        fetch16(&sh.two.a[buf][r][(e >> 2) & 1][e & 3], rows + int64_t(r) * stride + 8 * b + (e & 7), r0 + r < L.rows);
      }
      if (tid < ROWS) fetch4(&sh.two.s[buf][tid], amax + int64_t(r0 + tid) * L.parts + b, r0 + tid < L.rows);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < WORDS; i += 32)
#pragma unroll
          for (int j = 0; j < W; ++j)
            if (lane + i < WORDS) fetch16(&sh.two.w[buf][warp][j][h][lane + i], w + (int64_t(8 * j) * quads + 2 * b + h) * WORDS + lane + i, (tile_n + 8 * j) * 16 < M.n);
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    for (int b = 0; b < blocks; ++b) {
      if (b + 1 < blocks) { fetch(b + 1); wait<1>(); } else wait<0>();
      __syncthreads();
      const int buf = b & 1;
      uint4 u[W][2], v[W][2];
#pragma unroll
      for (int j = 0; j < W; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4* p = sh.two.w[buf][warp][j][h];
          if constexpr (C == PLAIN8) { u[j][h] = p[lane]; v[j][h] = p[lane + 32]; }
          else { u[j][h] = t.decode4(t.load(p), m0, m1); v[j][h] = t.decode4(t.load_second(p), m0, m1); }
        }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        int d[W][2][4];
#pragma unroll
        for (int e = 0; e < 8 * W; ++e) d[e >> 3][(e >> 2) & 1][e & 3] = kFloatBits;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 x = sh.two.a[buf][16 * g + (lane >> 2)][h][lane & 3], y = sh.two.a[buf][16 * g + 8 + (lane >> 2)][h][lane & 3];
#pragma unroll
          for (int j = 0; j < W; ++j) {
            mma(d[j][0], x.x, y.x, x.y, y.y, u[j][h].x, u[j][h].y);
            mma(d[j][1], x.x, y.x, x.y, y.y, v[j][h].x, v[j][h].y);
            mma(d[j][0], x.z, y.z, x.w, y.w, u[j][h].z, u[j][h].w);
            mma(d[j][1], x.z, y.z, x.w, y.w, v[j][h].z, v[j][h].w);
          }
        }
        const float sx = sh.two.s[buf][16 * g + (lane >> 2)], sy = sh.two.s[buf][16 * g + 8 + (lane >> 2)];
#pragma unroll
        for (int e = 0; e < 8 * W; ++e) acc[e >> 3][g][(e >> 2) & 1].f[e & 3] += (__int_as_float(d[e >> 3][(e >> 2) & 1][e & 3]) - kFloatBase) * (e & 2 ? sy : sx);
      }
      __syncthreads();
    }
  };
  auto loop = [&](auto tag) {
    constexpr int C = decltype(tag)::value;
    uint32_t m0 = 0, m1 = 0;
    const Step<C == PLAIN8 ? int(T4) : C> t(lane), b(32 + lane);
    if constexpr (C != PLAIN8) Step<C>::masks(lane, m0, m1);
    const uint4* w;
    if constexpr (C == PLAIN8) w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * 64;
    else w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * Spec<C>::words;
    auto fetch = [&](int q) {
      const int buf = q % kDepth;
#pragma unroll
      for (int i = 0; i < ROWS * 4; i += 32 * kWarps) {
        const int e = i + tid, r = e >> 2;
        fetch16(&sh.in.a[buf][r][e & 3], rows + int64_t(r) * stride + 4 * q + (e & 3), r0 + r < L.rows);
      }
      if constexpr (C == PLAIN8) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < W; ++j)
            fetch16(&sh.in.w[buf][warp][j][lane + 32 * i], w + (int64_t(8 * j) * quads + q) * 64 + lane + 32 * i, (tile_n + 8 * j) * 16 < M.n);
      } else {
#pragma unroll
        for (int i = 0; i < Spec<C>::words; i += 32)
#pragma unroll
          for (int j = 0; j < W; ++j)
            if (lane + i < Spec<C>::words)
              fetch16(&sh.in.w[buf][warp][j][lane + i], w + (int64_t(8 * j) * quads + q) * Spec<C>::words + lane + i, (tile_n + 8 * j) * 16 < M.n);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    for (int q = 0; q < kDepth - 1 && q < quads; ++q) fetch(q);
    for (int q = 0; q < quads; ++q) {
      const int buf = q % kDepth, ahead = min(kDepth - 2, quads - 1 - q);
      if (q && q + kDepth - 2 < quads) fetch(q + kDepth - 2);  // its buffer was last used two steps ago
      // Groups still allowed in flight; the instruction takes only constants.
      if (ahead >= kDepth - 2) wait<kDepth - 2>();
      else if (ahead == 1) wait<1>();
      else wait<0>();
      __syncthreads();
      uint4 u[W], v[W];
#pragma unroll
      for (int j = 0; j < W; ++j) {
      if constexpr (C == PLAIN8) {
        u[j] = sh.in.w[buf][warp][j][lane];
        v[j] = sh.in.w[buf][warp][j][lane + 32];
      } else {
        const auto r = t.load(sh.in.w[buf][warp][j]), s = b.load(sh.in.w[buf][warp][j]);
#define FITQK_D(S, R) make_uint4(S.decode(R.hi.x, R.lo.x, R.f0.x, R.f1.x, m0, m1), S.decode(R.hi.y, R.lo.y, R.f0.y, R.f1.y, m0, m1), \
                                 S.decode(R.hi.z, R.lo.z, R.f0.z, R.f1.z, m0, m1), S.decode(R.hi.w, R.lo.w, R.f0.w, R.f1.w, m0, m1))
        u[j] = FITQK_D(t, r);
        v[j] = FITQK_D(b, s);
#undef FITQK_D
      }
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const uint4 x = sh.in.a[buf][16 * g + (lane >> 2)][lane & 3], y = sh.in.a[buf][16 * g + 8 + (lane >> 2)][lane & 3];
#pragma unroll
        for (int j = 0; j < W; ++j) {
          mma(acc[j][g][0].d, x.x, y.x, x.y, y.y, u[j].x, u[j].y);
          mma(acc[j][g][1].d, x.x, y.x, x.y, y.y, v[j].x, v[j].y);
          mma(acc[j][g][0].d, x.z, y.z, x.w, y.w, u[j].z, u[j].w);
          mma(acc[j][g][1].d, x.z, y.z, x.w, y.w, v[j].z, v[j].w);
        }
      }
      __syncthreads();
    }
  };
  if constexpr (B) with_code<B>(M.code, by_block);
  else with_code<B>(M.code, loop);

  const int c = (lane & 3) * 2;
#pragma unroll
  for (int half = 0; half < (ROWS + 63) / 64; ++half) {
    constexpr int H = (ROWS > 64 ? 64 : ROWS) / 16;
#pragma unroll
    for (int j = 0; j < W; ++j) {
      const int from = col + kCols * j;
      if (from + warp * 16 >= M.n) break;
#pragma unroll
      for (int g = 0; g < H; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) {  // e: which row of the pair, which 8 outputs
          const int r = 16 * g + (lane >> 2) + 8 * (e & 1), row = r0 + 64 * half + r, o = warp * 16 + 8 * (e >> 1) + c;
          if (row >= L.rows) continue;
          const Epilogue<B> end(M.code, M.unit, B ? 0.0f : amax[row], asum[row]);
          const Sums<B>& sums = acc[j][4 * half + g][e >> 1];
          sh.y[r][j][o] = end(sums.bits(2 * (e & 1)), row_scale<B>(M.s_row, from + o));
          sh.y[r][j][o + 1] = end(sums.bits(2 * (e & 1) + 1), row_scale<B>(M.s_row, from + o + 1));
        }
    }
    __syncthreads();
    for (int job = warp; job < 16 * H * W; job += kWarps) {
      const int j = job % W, r = job / W, from = col + kCols * j;
      if (r0 + 64 * half + r >= L.rows) break;
      if (from >= M.n) continue;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = from + lane + 32 * i < M.n ? sh.y[r][j][lane + 32 * i] : 0.0f;
      rotate_store(M, v, from, lane, out + int64_t(r0 + 64 * half + r) * L.width);
    }
    __syncthreads();
  }
}

template <int ROWS, int W, bool B>
static void launch(Layer L, const Converted& in, at::Tensor& out) {
  L.blocks = 0;  // recount: a block never spans two matrices
  for (int i = 0; i < L.count; ++i) {
    L.m[i].block0 = L.blocks;
    L.m[i].blocks = (L.m[i].n + kCols * W - 1) / (kCols * W);
    L.blocks += L.m[i].blocks;
  }
  constexpr size_t bytes = shared_bytes<ROWS, W, B>();
  C10_CUDA_CHECK(cudaFuncSetAttribute(wide<ROWS, W, B>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
  wide<ROWS, W, B><<<dim3(L.blocks, (L.rows + ROWS - 1) / ROWS), 32 * kWarps, bytes, at::cuda::getCurrentCUDAStream()>>>(
      L, in.a.data_ptr<int8_t>(), in.amax.data_ptr<float>(), in.asum.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor large_batch(Layer L, const Converted& in, bool blocks) {
  auto out = at::empty({L.rows, L.width}, in.a.options().dtype(at::kBFloat16));
  // Pick the block shape by estimated time: rounds of blocks over the card, times the cost of one round relative to 128 rows x
  // 128 outputs (measured on an A100). The wide shape does the least work per token but needs enough blocks to fill the card.
  const float sms = at::cuda::getDeviceProperties(in.a.get_device())->multiProcessorCount;
  auto cost = [&](int rows, int w, float round) {
    int blocks = 0;
    for (int i = 0; i < L.count; ++i) blocks += (L.m[i].n + kCols * w - 1) / (kCols * w);
    return round * std::max(1.0f, blocks * ((L.rows + rows - 1) / rows) / sms + 0.3f);
  };
  const float few = cost(64, 1, 0.8f), base = cost(128, 1, 1.0f), broad = cost(128, 2, 1.55f);
  auto run = [&](auto b) {
    constexpr bool B = decltype(b)::value;
    if (broad <= base && broad <= few) launch<128, 2, B>(L, in, out);
    else if (base <= few) launch<128, 1, B>(L, in, out);
    else launch<64, 1, B>(L, in, out);
  };
  blocks ? run(std::true_type{}) : run(std::false_type{});
  return out;
}

}  // namespace fitqk
