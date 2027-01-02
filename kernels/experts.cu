// SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layer: y[m] = sum over the token's experts of weight * down(silu(gate(x)) * up(x)).
//
//   route    sort the (token, expert) pairs by expert and cut them into tiles of at most R rows
//   multiply gate and up of every tile, all from one shared int8 input (experts without a gate: only up)
//   activate per pair: scale, undo the rotation, act(gate) * up, rotate and convert for the expert's down matrix
//   multiply down
//   combine  per token: scale, undo the rotation, weight and add
//
// The number of launches and blocks depends only on tensor shapes, never on the routing, so CUDA graphs can record it.
#include "layer.cuh"
#include "ops.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace fitqk {

struct ExpertMat {  // 48 bytes, filled by Python: see expert_table() in the plugin
  const void* w;
  const void* s_row;  // see row_scale
  const uint32_t* signs;
  const uint32_t* sign_in;
  float unit;
  int code, rots_in, rot_out;  // rots_in: low half-word rot_in; high half-word, if not 0, this expert's own inner size / 16, for layers with experts of
                               // different sizes. rot_out: low half-word for the matrix; high half-word, if not 0, for its second half of the rows (up);
                               // bit 15: some outputs are always 0. Their bits (1 = off) follow the signs
  __device__ __forceinline__ bool masked() const { return rot_out & 0x8000; }
  __device__ __forceinline__ int rot_in() const { return rots_in & 0xffff; }
  __device__ __forceinline__ int inner(int layer) const { return rots_in >> 16 ? (rots_in >> 16) * 16 : layer; }
  __device__ __forceinline__ int rot_at(int col, int n) const { return rot_out >> 16 && 2 * col >= n ? rot_out >> 16 : rot_out & 0x7fff; }
};
static_assert(sizeof(ExpertMat) == 48);

__global__ void __launch_bounds__(kRouteThreads) route(Pairs P) {
  __shared__ int count[kRouteThreads], next[kRouteThreads], scratch[32];
  route_pairs(P, count, next, scratch);
}

struct Product {  // one matrix kind (gate_up or down) of all experts
  const ExpertMat* table;
  const int8_t* a;
  int* partial;            // [slice][position][n] raw sums, when the inputs are sliced
  __nv_bfloat16* done;     // [position][n] finished outputs, when they are not
  const float* peaks;      // of the input rows
  const int* sums;
  int n, k, slices, blocks;
  bool by_token;  // input rows are tokens (gate_up) or positions (down)
  int parts;      // outputs per inner value (gate_up)
  int scales;     // activation scales per input row
  // Rows and columns of one expert's own matrix; n and k are the largest ones, and the strides.
  __device__ __forceinline__ int rows(const ExpertMat& M) const { return by_token ? M.inner(n / parts) * parts : n; }
  __device__ __forceinline__ int cols(const ExpertMat& M) const { return by_token ? k : (M.inner(k) + 63) / 64 * 64; }
};

__device__ __forceinline__ void fetch16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void fetch4(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 4 : 0) : "memory");
}
template <int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// Tiles of up to 16 rows stream weights per warp (stream_quads): many blocks overlap and hide the latency. Larger tiles bring rows and weights into
// shared memory two quads ahead, so the 8 warps share one copy of the rows.
// What a block of multiply_experts holds of 2 x 128 inputs (by_block). Over the limit for fixed sizes, so it is given at launch.
template <int R> struct TwoBlocks { uint4 w[2][kWarps][2][64], a[2][R][2][4]; float s[2][R]; };

// 0 means no minimum of blocks per SM. A minimum of 1 is something else: the compiler then takes more registers, and tiles of up to 32 rows get slower.
template <int R, bool B>
__global__ void __launch_bounds__(32 * kWarps, R > 64 ? 2 : 0) multiply_experts(Pairs P, Product X) {
  constexpr bool FEW = R == 8;  // up to 8 rows: weights take the 16-row side of the instruction
  constexpr int G = FEW ? 1 : R / 16, H = FEW ? 1 : 2 * G;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slice = blockIdx.x % X.slices, rest = blockIdx.x / X.slices, block = rest % X.blocks, tile = rest / X.blocks;
  if (tile >= P.counts[0]) return;
  const int4 T = P.tiles[tile];
  const int tile_n = block * (kCols / 16) + warp;
  constexpr bool kAhead = R > 16;
  constexpr int kBuf = 3;
  constexpr bool kByBlock = B && kAhead, kInts = !B && kAhead;  // FITQ 2.0: 128 inputs at a time, see by_block
  union Shared {  // fixed size, at most 48 KiB
    WarpBuffer direct[kAhead ? 1 : kWarps];
    struct { uint4 a[kInts ? kBuf : 1][kInts ? R : 1][4], w[kInts ? kBuf : 1][kInts ? kWarps : 1][64]; } in;
    float y[R][kCols];
  };
  constexpr bool kBig = R > 64;  // over the 48 KiB of static shared memory: all of it is dynamic
  extern __shared__ __align__(16) unsigned char extra[];
  __shared__ __align__(16) unsigned char shared[kBig ? 16 : sizeof(Shared)];
  Shared& sh = *reinterpret_cast<Shared*>(kBig ? extra : shared);  // with by_block, sh.y shares the place of the buffers: it is written after their last use
  const ExpertMat& M = X.table[2 * T.x + (X.by_token ? 0 : 1)];
  const int own = X.rows(M);
  if (block * kCols >= own) return;
  const int quads = X.cols(M) >> 6, unit = B ? kBlockQuads : 1;
  const int q0 = quads / unit * slice / X.slices * unit, q1 = quads / unit * (slice + 1) / X.slices * unit, g = lane >> 2;
  const uint4* row[H];
#pragma unroll
  for (int i = 0; i < H; ++i) {
    const int r = 8 * i + g, at = T.y + r;
    row[i] = r < T.z ? reinterpret_cast<const uint4*>(X.a + int64_t(X.by_token ? P.sorted[at] / P.topk : at) * X.k) + (lane & 3) : nullptr;
  }
  // The scales of the rows behind a lane's sums (Sums::close). Rows that do not exist: any valid place, the result is dropped.
  constexpr int SR = FEW ? 2 : 2 * G;
  const float* scale_of[kAhead ? 1 : SR];
  if constexpr (B && !kAhead) {
#pragma unroll
    for (int i = 0; i < SR; ++i) {
      const int r = FEW ? 2 * (lane & 3) + i : 8 * i + g, at = T.y + (r < T.z ? r : 0);
      scale_of[i] = X.peaks + int64_t(X.by_token ? P.sorted[at] / P.topk : at) * X.scales;
    }
  }
  // Tiles above 16 rows: groups of 8 rows on the 8-wide side of the instruction (mma_few), one set of sums per group.
  Sums<B> acc[kAhead ? R / 8 : G][kAhead ? 1 : 2];
#pragma unroll
  for (int i = 0; i < (kAhead ? R / 8 : G); ++i) { acc[i][0].clear(); if constexpr (!kAhead) acc[i][1].clear(); }
  const uint4 zero = make_uint4(0, 0, 0, 0);
  auto step = [&](int q, const uint4& u, const uint4& v) {
    if constexpr (FEW) {
      const uint4 x = row[0] ? row[0][4 * q] : zero;
      mma_few(acc[0][0].d, u.x, v.x, u.y, v.y, x.x, x.y);
      mma_few(acc[0][0].d, u.z, v.z, u.w, v.w, x.z, x.w);
    } else if constexpr (kAhead) {
#pragma unroll
      for (int i = 0; i < R / 8; ++i) {
        if (8 * i >= T.z) break;
        const uint4 x = sh.in.a[q % kBuf][8 * i + g][lane & 3];
        mma_few(acc[i][0].d, u.x, v.x, u.y, v.y, x.x, x.y);
        mma_few(acc[i][0].d, u.z, v.z, u.w, v.w, x.z, x.w);
      }
    } else {
#pragma unroll
    for (int i = 0; i < G; ++i) {
      if (16 * i >= T.z) break;
      uint4 x, y;
      x = row[2 * i] ? row[2 * i][4 * q] : zero;
      y = row[2 * i + 1] ? row[2 * i + 1][4 * q] : zero;
      mma(acc[i][0].d, x.x, y.x, x.y, y.y, u.x, u.y);
      mma(acc[i][1].d, x.x, y.x, x.y, y.y, v.x, v.y);
      mma(acc[i][0].d, x.z, y.z, x.w, y.w, u.z, u.w);
      mma(acc[i][1].d, x.z, y.z, x.w, y.w, v.z, v.w);
    }
    }
    if constexpr (B && !kAhead) {
      if (q & 1) {
#pragma unroll
        for (int i = 0; i < G; ++i) {
          float x, y;
          x = scale_of[2 * i][q >> 1]; y = scale_of[2 * i + 1][q >> 1];
          acc[i][0].template close<FEW>(x, y);
          if constexpr (!FEW) acc[i][1].template close<FEW>(x, y);
        }
      }
    }
  };
  // Runs body(q, weights of quad q) with everything for quad q in place.
  auto ahead = [&](const uint4* w, int words, auto body) {
    const int8_t* src[R * 4 / (32 * kWarps) + 1];
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < R * 4 / (32 * kWarps) + 1; ++i) {
      const int e = i * 32 * kWarps + tid, r = e >> 2;
      src[i] = r < R && r < T.z ? X.a + int64_t(X.by_token ? P.sorted[T.y + r] / P.topk : T.y + r) * X.k + 16 * (e & 3) : nullptr;
    }
    auto fetch = [&](int q) {
#pragma unroll
      for (int i = 0; i < R * 4 / (32 * kWarps) + 1; ++i) {
        const int e = i * 32 * kWarps + tid;
        if (e < R * 4) fetch16(&sh.in.a[q % kBuf][e >> 2][e & 3], src[i] ? src[i] + int64_t(q) * 64 : X.a, src[i] != nullptr);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (lane + 32 * i < words) fetch16(&sh.in.w[q % kBuf][warp][lane + 32 * i], w + int64_t(q) * words + lane + 32 * i, true);
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    if (quads > 1) fetch(1);
    for (int q = 0; q < quads; ++q) {
      if (q && q + 1 < quads) fetch(q + 1);
      if (q + 1 < quads) wait<1>(); else wait<0>();
      __syncthreads();
      body(q, sh.in.w[q % kBuf][warp]);
      __syncthreads();
    }
  };
  // FITQ 2.0 with many rows. Integer and float sums for all rows together would take 160 registers, and above 128 only one block of threads fits on
  // an SM instead of two. So: bring in 128 inputs, decode their weights once, and finish them for one group of 8 rows after the other. Integer sums
  // exist for one group at a time.
  auto by_block = [&](const uint4* w, int words, auto decode) {
    TwoBlocks<R>& two = *reinterpret_cast<TwoBlocks<R>*>(extra);
    const int tid = threadIdx.x, r0 = tid >> 3;  // a thread brings the same 16 bytes of one row, or of two
    auto row_of = [&](int r) { return int64_t(X.by_token ? P.sorted[T.y + r] / P.topk : T.y + r); };
    const int8_t* src[R / 32];  // rows tid / 8 + 32 p
#pragma unroll
    for (int p = 0; p < R / 32; ++p) src[p] = r0 + 32 * p < T.z ? X.a + row_of(r0 + 32 * p) * X.k + 16 * (tid & 7) : nullptr;
    const float* scales = tid < R && tid < T.z ? X.peaks + row_of(tid) * X.scales : nullptr;
    const int blocks = quads / kBlockQuads;
    auto fetch = [&](int b) {
      const int buf = b & 1;
      // [quad][tile column] as in memory: 128 bytes of a row are 2 quads of 4 columns
#pragma unroll
      for (int p = 0; p < R / 32; ++p) fetch16(&two.a[buf][r0 + 32 * p][(tid >> 2) & 1][tid & 3], src[p] ? src[p] + int64_t(b) * 128 : X.a, src[p] != nullptr);
      if (tid < R) fetch4(&two.s[buf][tid], scales ? scales + b : X.peaks, scales != nullptr);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (lane + 32 * i < words) fetch16(&two.w[buf][warp][h][lane + 32 * i], w + (int64_t(b) * 2 + h) * words + lane + 32 * i, true);
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    for (int b = 0; b < blocks; ++b) {
      if (b + 1 < blocks) { fetch(b + 1); wait<1>(); } else wait<0>();
      __syncthreads();
      const int buf = b & 1;
      uint4 u[2], v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) decode(two.w[buf][warp][h], u[h], v[h]);
#pragma unroll
      for (int i = 0; i < R / 8; ++i) {
        if (8 * i >= T.z) break;
        int d[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) d[e] = kFloatBits;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 x = two.a[buf][8 * i + g][h][lane & 3];
          mma_few(d, u[h].x, v[h].x, u[h].y, v[h].y, x.x, x.y);
          mma_few(d, u[h].z, v[h].z, u[h].w, v[h].w, x.z, x.w);
        }
        const float2 sc = *reinterpret_cast<const float2*>(&two.s[buf][8 * i + 2 * (lane & 3)]);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][0].f[e] += (__int_as_float(d[e]) - kFloatBase) * (e & 1 ? sc.y : sc.x);
      }
      __syncthreads();
    }
  };
  auto loop = [&](auto tag) {
    constexpr int C = decltype(tag)::value;
    if constexpr (C == PLAIN8) {
      const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * 64;
      if constexpr (kByBlock) by_block(w, 64, [&](const uint4* p, uint4& u, uint4& v) { u = p[lane]; v = p[lane + 32]; });
      else if constexpr (kAhead) ahead(w, 64, [&](int q, const uint4* p) { step(q, p[lane], p[lane + 32]); });
      else for (int q = q0; q < q1; ++q) step(q, w[64 * q + lane], w[64 * q + lane + 32]);
    } else {
      const Step<C> t(lane), b(32 + lane);
      uint32_t m0, m1;
      Step<C>::masks(lane, m0, m1);
      const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * Spec<C>::words;
      auto body = [&](int q, const uint4* p) {
        const auto r = t.load(p), s = b.load(p);
#define FITQK_D(S, R) make_uint4(S.decode(R.hi.x, R.lo.x, R.f0.x, R.f1.x, m0, m1), S.decode(R.hi.y, R.lo.y, R.f0.y, R.f1.y, m0, m1), \
                                 S.decode(R.hi.z, R.lo.z, R.f0.z, R.f1.z, m0, m1), S.decode(R.hi.w, R.lo.w, R.f0.w, R.f1.w, m0, m1))
        step(q, FITQK_D(t, r), FITQK_D(b, s));
#undef FITQK_D
      };
      if constexpr (kByBlock) by_block(w, Spec<C>::words, [&](const uint4* p, uint4& u, uint4& v) { u = t.decode4(t.load(p), m0, m1); v = t.decode4(t.load_second(p), m0, m1); });
      else if constexpr (kAhead) ahead(w, Spec<C>::words, body);
      else {
        struct Inputs { uint4 x[H]; float s[SR]; };
        stream_quads<C>(sh.direct[warp], w, q0, q1, lane, [&](int q, auto odd) {
          Inputs in{};
#pragma unroll
          for (int i = 0; i < H; ++i)
            if (row[i] && q < q1) in.x[i] = row[i][4 * q];
          if constexpr (B && decltype(odd)::value) {  // slices begin at even quads
#pragma unroll
            for (int i = 0; i < SR; ++i)
              if (q < q1) in.s[i] = scale_of[i][q >> 1];
          }
          return in;
        }, [&](int, const Inputs& in, const uint4& u, const uint4& v, auto odd) {
          const uint4& x = in.x[0];
          if constexpr (FEW) {
            mma_few(acc[0][0].d, u.x, v.x, u.y, v.y, x.x, x.y);
            mma_few(acc[0][0].d, u.z, v.z, u.w, v.w, x.z, x.w);
          } else {
            const uint4& y = in.x[1];
            mma(acc[0][0].d, x.x, y.x, x.y, y.y, u.x, u.y);
            mma(acc[0][1].d, x.x, y.x, x.y, y.y, v.x, v.y);
            mma(acc[0][0].d, x.z, y.z, x.w, y.w, u.z, u.w);
            mma(acc[0][1].d, x.z, y.z, x.w, y.w, v.z, v.w);
          }
          if constexpr (B && decltype(odd)::value) {
            acc[0][0].template close<FEW>(in.s[0], in.s[1]);
            if constexpr (!FEW) acc[0][1].template close<FEW>(in.s[0], in.s[1]);
          }
        });
      }
    }
  };
  with_code<B>(M.code, loop);
  const int c = (lane & 3) * 2;
  if (X.done) {
    if constexpr (!kAhead) __syncthreads();  // sh.y takes the place of the buffers other warps may still be reading
    if constexpr (FEW) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = c + i, at = T.y + r;
        if (r >= T.z) break;
        const int from = X.by_token ? P.sorted[at] / P.topk : at;
        const Epilogue<B> end(M.code, M.unit, B ? 0.0f : X.peaks[from], X.sums[from]);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int o = warp * 16 + g + 8 * e;
          sh.y[r][o] = end(acc[0][0].bits(2 * e + i), row_scale<B>(M.s_row, block * kCols + o));
        }
      }
    } else if constexpr (kAhead) {
#pragma unroll
      for (int i = 0; i < R / 8; ++i)
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
          const int r = 8 * i + c + ii, at = T.y + r;
          if (r >= T.z) break;
          const int from = X.by_token ? P.sorted[at] / P.topk : at;
          const Epilogue<B> end(M.code, M.unit, B ? 0.0f : X.peaks[from], X.sums[from]);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int o = warp * 16 + g + 8 * e;
            sh.y[r][o] = end(acc[i][0].bits(2 * e + ii), row_scale<B>(M.s_row, block * kCols + o));
          }
        }
    } else {
#pragma unroll
    for (int i = 0; i < 2 * G; ++i) {
      const int r = 8 * i + g, at = T.y + r;
      if (r >= T.z) break;
      const int from = X.by_token ? P.sorted[at] / P.topk : at;
      const Epilogue<B> end(M.code, M.unit, B ? 0.0f : X.peaks[from], X.sums[from]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int o = warp * 16 + 8 * (e >> 1) + c + (e & 1);
        sh.y[r][o] = end(acc[i >> 1][e >> 1].bits(2 * (i & 1) + (e & 1)), row_scale<B>(M.s_row, block * kCols + o));
      }
    }
    }
    __syncthreads();
    uint32_t flip = 0, off = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (M.rot_out > 1) flip |= ((M.signs[block * 4 + i] >> lane) & 1u) << i;
    if (M.masked())
#pragma unroll
      for (int i = 0; i < 4; ++i) off |= ((M.signs[own / 32 + block * 4 + i] >> lane) & 1u) << i;
    for (int r = warp; r < T.z; r += kWarps) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = sh.y[r][lane + 32 * i];
      unrotate128(v, M.rot_at(block * kCols, own), lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) X.done[int64_t(T.y + r) * X.n + block * kCols + lane + 32 * i] = __float2bfloat16_rn((off >> i) & 1 ? 0.0f : (flip >> i) & 1 ? -v[i] : v[i]);
    }
    return;
  }
  if constexpr (FEW) {
    int* o = X.partial + (int64_t(slice) * P.pairs + T.y) * X.n + tile_n * 16 + g;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (c + (i & 1) < T.z) o[int64_t(c + (i & 1)) * X.n + 8 * (i >> 1)] = acc[0][0].bits(i);
    return;
  }
  if constexpr (!kAhead) {  // tiles above 16 rows are never sliced
  int* out = X.partial + (int64_t(slice) * P.pairs + T.y) * X.n + tile_n * 16 + c;
#pragma unroll
  for (int i = 0; i < 2 * G; ++i) {
    if (8 * i + g >= T.z) break;
    int* o = out + int64_t(8 * i + g) * X.n;
    *reinterpret_cast<int2*>(o) = make_int2(acc[i >> 1][0].bits(2 * (i & 1)), acc[i >> 1][0].bits(2 * (i & 1) + 1));
    *reinterpret_cast<int2*>(o + 8) = make_int2(acc[i >> 1][1].bits(2 * (i & 1)), acc[i >> 1][1].bits(2 * (i & 1) + 1));
  }
  }
}

// Small-M expert tiles: R rows (8 or 16) per tile, weights streamed once with the plugin's stream_quads and
// multiplied as 8-row groups with the swapped-operand mma_few instruction. For R=16, empty 8-row groups are
// skipped and each group still holds its own integer sums, so the result is bit-identical to multiply_experts.
// FITQ 1.0 only (B=false).
template <int R, int MINB = 0>
__global__ void __launch_bounds__(32 * kWarps, MINB) multiply_experts_small(Pairs P, Product X) {
  static_assert(R == 8 || R == 16, "small tile is 8 or 16 rows");
  constexpr int NG = R / 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slice = blockIdx.x % X.slices, rest = blockIdx.x / X.slices, block = rest % X.blocks, tile = rest / X.blocks;
  if (tile >= P.counts[0]) return;
  const int4 T = P.tiles[tile];
  const int tile_n = block * (kCols / 16) + warp;
  union Shared {
    WarpBuffer direct[kWarps];
    float y[R][kCols];
  };
  __shared__ __align__(16) unsigned char shared[sizeof(Shared)];
  Shared& sh = *reinterpret_cast<Shared*>(shared);
  const ExpertMat& M = X.table[2 * T.x + (X.by_token ? 0 : 1)];
  const int own = X.rows(M);
  if (block * kCols >= own) return;
  const int quads = X.cols(M) >> 6;
  const int q0 = quads * slice / X.slices, q1 = quads * (slice + 1) / X.slices;
  const int g = lane >> 2;
  const uint4* row[NG];
#pragma unroll
  for (int i = 0; i < NG; ++i) {
    const int r = 8 * i + g, at = T.y + r;
    row[i] = r < T.z ? reinterpret_cast<const uint4*>(X.a + int64_t(X.by_token ? P.sorted[at] / P.topk : at) * X.k) + (lane & 3) : nullptr;
  }
  Sums<false> acc[NG];
#pragma unroll
  for (int i = 0; i < NG; ++i) acc[i].clear();
  const uint4 zero = make_uint4(0, 0, 0, 0);
  with_code<false>(M.code, [&](auto tag) {
    constexpr int C = decltype(tag)::value;
    if constexpr (C == PLAIN8) {
      const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * 64;
      for (int q = q0; q < q1; ++q) {
        const uint4 u = w[64 * q + lane], v = w[64 * q + lane + 32];
#pragma unroll
        for (int i = 0; i < NG; ++i) {
          if (8 * i >= T.z) continue;
          const uint4 x = row[i] ? row[i][4 * q] : zero;
          mma_few(acc[i].d, u.x, v.x, u.y, v.y, x.x, x.y);
          mma_few(acc[i].d, u.z, v.z, u.w, v.w, x.z, x.w);
        }
      }
    } else {
      const uint4* w = static_cast<const uint4*>(M.w) + int64_t(tile_n) * quads * Spec<C>::words;
      struct Inputs { uint4 x[NG]; };
      stream_quads<C>(sh.direct[warp], w, q0, q1, lane, [&](int q, auto) {
        Inputs in{};
#pragma unroll
        for (int i = 0; i < NG; ++i) if (row[i] && q < q1) in.x[i] = row[i][4 * q];
        return in;
      }, [&](int, const Inputs& in, const uint4& u, const uint4& v, auto) {
#pragma unroll
        for (int i = 0; i < NG; ++i) {
          if (8 * i >= T.z) continue;
          const uint4& x = in.x[i];
          mma_few(acc[i].d, u.x, v.x, u.y, v.y, x.x, x.y);
          mma_few(acc[i].d, u.z, v.z, u.w, v.w, x.z, x.w);
        }
      });
    }
  });
  const int c = (lane & 3) * 2;
  if (X.done) {
    __syncthreads();
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
      for (int ii = 0; ii < 2; ++ii) {
        const int r = 8 * gi + c + ii, at = T.y + r;
        if (r >= T.z) continue;
        const int from = X.by_token ? P.sorted[at] / P.topk : at;
        const Epilogue<false> end(M.code, M.unit, X.peaks[from], X.sums[from]);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int o = warp * 16 + g + 8 * e;
          sh.y[r][o] = end(acc[gi].bits(2 * e + ii), row_scale<false>(M.s_row, block * kCols + o));
        }
      }
    }
    __syncthreads();
    uint32_t flip = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (M.rot_out > 1) flip |= ((M.signs[block * 4 + i] >> lane) & 1u) << i;
    for (int r = warp; r < T.z; r += kWarps) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = sh.y[r][lane + 32 * i];
      unrotate128(v, M.rot_at(block * kCols, own), lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) X.done[int64_t(T.y + r) * X.n + block * kCols + lane + 32 * i] = __float2bfloat16_rn((flip >> i) & 1 ? -v[i] : v[i]);
    }
    return;
  }
  int* o = X.partial + (int64_t(slice) * P.pairs + T.y) * X.n + tile_n * 16 + g;
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
    if (8 * gi >= T.z) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 8 * gi + c + (i & 1);
      if (r < T.z) o[int64_t(r) * X.n + 8 * (i >> 1)] = acc[gi].bits(i);
    }
  }
}

// 128 finished outputs of one row in one warp: add slices, scale, undo rotation and signs.
template <bool B>
__device__ __forceinline__ void finish128(const Pairs& P, const Product& X, const ExpertMat& M, int at, int col, float peak, int sum, int lane, float (&v)[4]) {
  if (X.done) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(X.done[int64_t(at) * X.n + col + lane + 32 * i]);
    return;
  }
  const Epilogue<B> end(M.code, M.unit, peak, sum);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = col + lane + 32 * i;
    int acc = 0;
#pragma unroll 4
    for (int s = 0; s < X.slices; ++s) acc = add_sums<B>(acc, X.partial[(int64_t(s) * P.pairs + at) * X.n + c]);
    v[i] = end(acc, row_scale<B>(M.s_row, c));
  }
  unrotate128(v, M.rot_at(col, X.rows(M)), lane);
  if (M.rot_out > 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = col + lane + 32 * i;
      if ((M.signs[c >> 5] >> (c & 31)) & 1) v[i] = -v[i];
    }
  if (M.masked())
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = col + lane + 32 * i;
      if ((M.signs[(X.rows(M) + c) >> 5] >> (c & 31)) & 1) v[i] = 0.0f;
    }
  // Large batches store these values as bf16. Round here too, so that a token's result does not depend on how many come with it.
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
}

template <int R> __device__ __forceinline__ void hadamard_pass(float* s, int k, int stride) {
  for (int j = threadIdx.x; j < k / R; j += blockDim.x) {
    float* p = s + (j / stride) * stride * R + j % stride;
    float v[R];
#pragma unroll
    for (int i = 0; i < R; ++i) v[i] = p[i * stride];
#pragma unroll
    for (int d = 1; d < R; d <<= 1)
#pragma unroll
      for (int i = 0; i < R; ++i)
        if (!(i & d)) { const float x = v[i], y = v[i | d]; v[i] = x + y; v[i | d] = x - y; }
#pragma unroll
    for (int i = 0; i < R; ++i) p[i * stride] = v[i];
  }
  __syncthreads();
}

// act(gate) * up, or act(up) for experts without a gate. Numbering shared with the plugin (ACTIVATIONS in quant.py).
struct Activation {
  int kind;  // 0: silu; 1: silu with hard limits, gate from above and up on both sides; 2: silu with cap * tanh(x / cap); 3: gelu, tanh form;
             // 4: no gate, the square of relu(up_cap * tanh(x / up_cap))
  float gate, up;
  __host__ __device__ __forceinline__ int parts() const { return kind == 4 ? 1 : 2; }  // outputs per inner value: gate and up, or up alone
  __device__ __forceinline__ float operator()(const float* s, int i, int I) const {
    if (kind != 4) return gated(s[i], s[I + i]);
    const float r = fmaxf(up * tanhf(s[i] / up), 0.0f);
    return r * r;
  }
  __device__ __forceinline__ float gated(float g, float u) const {
    if (kind == 3) return 0.5f * g * (1.0f + tanhf(0.79788456f * (g + 0.044715f * g * g * g))) * u;  // sqrt(2 / pi); as torch's gelu(approximate="tanh")
    if (kind == 1) {
      g = fminf(g, gate);
      u = fmaxf(-up, fminf(u, up));
    }
    const float open = 1.0f / (1.0f + __expf(-g));
    if (kind == 2) {  // the sigmoid sees the value before the cap
      g = gate * tanhf(g / gate);
      u = up * tanhf(u / up);
    }
    return g * open * u;
  }
};

// AW warps: many for few rows, where a block's chain of memory reads decides the time.
template <int AW, bool B>
__global__ void __launch_bounds__(32 * AW) activate(Pairs P, Product X, Activation act, const ExpertMat* down, const float* peaks, const int* sums, int k2, int8_t* a, float* amax, int* asum) {
  extern __shared__ __align__(16) float s[];
  __shared__ float top[AW];
  __shared__ int tot[AW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, at = blockIdx.x;
  // Positions are filled from 0 without gaps; the last tile ends at the last one.
  const int tiles = P.counts[0];
  if (!tiles) return;
  const int4 last = P.tiles[tiles - 1];
  if (at >= last.y + last.z) return;
  const int pair = P.sorted[at], token = pair / P.topk, e = P.expert(pair);
  const ExpertMat& U = X.table[2 * e];
  const ExpertMat& D = down[2 * e + 1];
  const int I = U.inner(X.n / act.parts()), rot = D.rot_in();
  for (int b = warp; b * kCols < X.rows(U); b += AW) {
    float v[4];
    finish128<B>(P, X, U, at, b * kCols, B ? 0.0f : peaks[token], sums[token], lane, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) s[b * kCols + lane + 32 * i] = v[i];
  }
  __syncthreads();
  float norm = 1;
  for (int d = 1; d < rot; d <<= 1) norm *= 0.70710678118654752f;
  for (int i = tid; i < I; i += 32 * AW) {
    float h = act(s, i, I) * norm;
    if (rot > 1 && (D.sign_in[i >> 5] >> (i & 31)) & 1) h = -h;
    s[i] = h;
  }
  __syncthreads();
  int stride = 1;
  for (; stride * 8 <= rot; stride *= 8) hadamard_pass<8>(s, I, stride);
  if (stride * 4 <= rot) { hadamard_pass<4>(s, I, stride); stride *= 4; }
  if (stride * 2 <= rot) hadamard_pass<2>(s, I, stride);
  for (int i = I + tid; i < k2; i += 32 * AW) s[i] = 0;
  if constexpr (B) {
    __shared__ float parts[AW];
    __syncthreads();
    float sum = 0;
    for (int b = warp; b < k2 / 128; b += AW)
      sum += convert_block(s, b, lane, reinterpret_cast<uint32_t*>(a + int64_t(at) * k2), amax + int64_t(at) * (k2 / 128));
    if (!lane) parts[warp] = sum;
    __syncthreads();
    if (!tid) {
      for (int i = 1; i < AW; ++i) sum += parts[i];
      asum[at] = __float_as_int(sum);
    }
    return;
  }
  float peak = 0;
  for (int i = tid; i < I; i += 32 * AW) peak = fmaxf(peak, fabsf(s[i]));
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  if (!lane) top[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < AW; ++i) peak = fmaxf(peak, top[i]);
  peak = fmaxf(peak, 1e-8f);
  const float scale = 127.0f / peak;
  int sum = 0;
  uint32_t* out = reinterpret_cast<uint32_t*>(a + int64_t(at) * k2);
  for (int w = tid; w < k2 / 4; w += 32 * AW) {
    const int c = (w & ~15) * 4 + (w & 3) * 16 + ((w >> 2) & 3) * 4;
    uint32_t p = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = max(-127, min(127, __float2int_rn(s[c + i] * scale)));
      sum += t;
      p |= (uint32_t(t) & 255u) << (8 * i);
    }
    out[w] = p;
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  if (!lane) tot[warp] = sum;
  __syncthreads();
  if (!tid) {
    for (int i = 1; i < AW; ++i) sum += tot[i];
    amax[at] = peak;
    asum[at] = sum;
  }
}

template <class W> __device__ __forceinline__ float weight_of(const W* w, int pair) {
  if constexpr (std::is_same_v<W, float>) return w[pair];
  else return __bfloat162float(w[pair]);
}

// Sliced sums (few tokens): a block does 128 outputs of one token, its warps take the experts in parallel.
template <class W, bool B>
__global__ void __launch_bounds__(32 * kWarps) combine(Pairs P, Product X, const float* peaks, const int* sums, const W* weights, int tokens, __nv_bfloat16* out) {
  __shared__ float s[kWarps][kCols];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, token = blockIdx.x / X.blocks, col = blockIdx.x % X.blocks * kCols;
  float y[4] = {};
  for (int t = warp; t < P.topk; t += kWarps) {
    const int pair = token * P.topk + t, at = P.place[pair];
    if (at < 0) continue;
    float v[4];
    finish128<B>(P, X, X.table[2 * P.expert(pair) + 1], at, col, B ? 0.0f : peaks[at], sums[at], lane, v);
    const float w = weight_of(weights, pair);
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] += w * v[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) s[warp][lane + 32 * i] = y[i];
  __syncthreads();
  for (int c = threadIdx.x; c < kCols; c += 32 * kWarps) {
    float z = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) z += s[i][c];
    out[int64_t(token) * X.n + col + c] = __float2bfloat16_rn(z);
  }
}

// Finished outputs: only the weighted sum is left, four neighbouring outputs per thread.
template <class W>
__global__ void __launch_bounds__(32 * kWarps) add_up(Pairs P, Product X, const W* weights, int tokens, __nv_bfloat16* out) {
  const int64_t job = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  const int token = job / X.blocks, c = job % X.blocks * kCols + (threadIdx.x & 31) * 4;
  if (token >= tokens) return;
  float y[4] = {};
#pragma unroll 4
  for (int t = 0; t < P.topk; ++t) {
    const int pair = token * P.topk + t, at = P.place[pair];
    const uint2 v = at >= 0 ? *reinterpret_cast<const uint2*>(X.done + int64_t(at) * X.n + c) : make_uint2(0, 0);
    const float w = at >= 0 ? weight_of(weights, pair) : 0.0f;  // a skipped pair's weight may be unset memory
    y[0] += w * __uint_as_float(v.x << 16);
    y[1] += w * __uint_as_float(v.x & 0xffff0000u);
    y[2] += w * __uint_as_float(v.y << 16);
    y[3] += w * __uint_as_float(v.y & 0xffff0000u);
  }
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + int64_t(token) * X.n + c);
  o[0] = __floats2bfloat162_rn(y[0], y[1]);
  o[1] = __floats2bfloat162_rn(y[2], y[3]);
}

static int few_limit() {  // tokens per expert up to which tiles of 8 rows are used
  static const int v = getenv("FITQK_FEW") ? atoi(getenv("FITQK_FEW")) : 2;
  return v;
}

namespace {
constexpr int kExpertFuseRoute = 1;
constexpr int kExpertKT3 = 2;
constexpr int kExpertAdaptive = 4;
constexpr int kExpertAllocOut = 8;
constexpr int kExpertSmallLB4 = 16;

struct ExpertPlan {
  int64_t m, d, inner, n, topk, pairs, parts, out_up, k2, padded_d;
  int rows, max_tiles, blocks_up, blocks_dn, slices_up, slices_dn;
  bool blocks, fuse_route, kt3, adaptive, alloc_out, small_lb4;
  int act_warps_arg, slice_target, rows_override;
  size_t off[12];
  size_t total;
};

static size_t align_ws(size_t x) { return (x + 255) & ~size_t(255); }

static int choose_rows(int64_t load, bool blocks, int rows_override) {
  if (rows_override > 0) {
    TORCH_CHECK(rows_override == 8 || rows_override == 16 || rows_override == 32 || rows_override == 64 || rows_override == 128,
                "rows_override must be 8, 16, 32, 64 or 128");
    return rows_override;
  }
  return load <= few_limit() ? 8 : load <= (blocks ? 2 : 8) ? 16 : load <= 24 ? 32 : load <= 56 ? 64 : 128;
}

static int choose_slices(int rows, int64_t pairs, int64_t n, int blocks_n, int64_t k_pad, bool blocks, int slice_target) {
  if (rows > 16 || pairs == 0) return 1;
  const int busy = int(std::min(pairs, n)) * blocks_n;
  const int target = blocks ? 100 : (slice_target > 0 ? slice_target : 150);
  int slices = std::max(1, std::min((target + busy - 1) / busy, int(k_pad / 128)));
  if (blocks && rows <= 16 && busy > 216 && busy <= 340) slices = std::min(2, int(k_pad / 128));
  return slices;
}

static ExpertPlan make_plan(int64_t m, int64_t d, int64_t inner, int64_t topk, int64_t n, int64_t act, bool blocks,
                            int64_t flags, int64_t act_warps_arg, int64_t slice_target_arg, int64_t rows_override_arg) {
  ExpertPlan p{};
  p.m = m; p.d = d; p.inner = inner; p.n = n; p.topk = topk;
  p.pairs = m * topk;
  p.parts = (act == 4) ? 1 : 2;
  p.out_up = p.parts * inner;
  p.k2 = (inner + 63) / 64 * 64;
  p.padded_d = (d + 63) / 64 * 64;
  p.blocks = blocks;
  p.fuse_route = (flags & kExpertFuseRoute) && !blocks;
  p.kt3 = (flags & (kExpertKT3 | kExpertSmallLB4)) && !blocks;
  p.adaptive = (flags & kExpertAdaptive) != 0;
  p.alloc_out = (flags & kExpertAllocOut) != 0;
  p.small_lb4 = (flags & kExpertSmallLB4) != 0;
  p.act_warps_arg = int(act_warps_arg);
  p.slice_target = int(slice_target_arg);
  p.rows_override = int(rows_override_arg);
  TORCH_CHECK(act_warps_arg == 0 || act_warps_arg == 4 || act_warps_arg == 8 || act_warps_arg == 16 || act_warps_arg == 32,
              "act_warps must be 0, 4, 8, 16 or 32");  // here, before any kernel is launched
  const int64_t load = n > 0 ? p.pairs / n : 0;
  p.rows = choose_rows(load, blocks, p.rows_override);
  p.max_tiles = int(std::min<int64_t>(p.pairs, n + p.pairs / p.rows));
  p.blocks_up = int((p.out_up + 127) / 128);
  p.blocks_dn = int((d + 127) / 128);
  p.slices_up = choose_slices(p.rows, p.pairs, n, p.blocks_up, p.padded_d, blocks, p.slice_target);
  p.slices_dn = choose_slices(p.rows, p.pairs, n, p.blocks_dn, p.k2, blocks, p.slice_target);
  size_t at = 0;
  auto add = [&](int idx, size_t bytes) { p.off[idx] = at; at += align_ws(bytes); };
  add(0, size_t(p.pairs) * 4);                                           // sorted
  add(1, size_t(p.pairs) * 4);                                           // place
  add(2, size_t(p.max_tiles) * 16);                                      // tiles
  add(3, 4);                                                             // counts
  add(4, size_t(m) * p.padded_d);                                        // a (int8)
  add(5, blocks ? size_t(m) * size_t(d / 128) * 4 : size_t(m) * 4);      // amax
  add(6, size_t(m) * 4);                                                 // asum
  add(7, p.slices_up == 1 ? size_t(p.pairs) * p.out_up * 2 : size_t(p.slices_up) * p.pairs * p.out_up * 4);
  add(8, size_t(p.pairs) * p.k2);                                        // a2
  add(9, blocks ? size_t(p.pairs) * size_t(p.k2 / 128) * 4 : size_t(p.pairs) * 4);  // peaks
  add(10, size_t(p.pairs) * 4);                                          // sums
  add(11, p.slices_dn == 1 ? size_t(p.pairs) * d * 2 : size_t(p.slices_dn) * p.pairs * d * 4);
  p.total = at;
  return p;
}

struct ExpertBuffers {
  int* sorted; int* place; int4* tiles; int* counts;
  int8_t* a; float* amax; int* asum;
  void* p1; int8_t* a2; float* peaks; int* sums; void* p2;
};

static ExpertBuffers carve(uint8_t* base, const ExpertPlan& p) {
  auto at = [&](int i) { return base + p.off[i]; };
  ExpertBuffers b;
  b.sorted = reinterpret_cast<int*>(at(0));
  b.place = reinterpret_cast<int*>(at(1));
  b.tiles = reinterpret_cast<int4*>(at(2));
  b.counts = reinterpret_cast<int*>(at(3));
  b.a = reinterpret_cast<int8_t*>(at(4));
  b.amax = reinterpret_cast<float*>(at(5));
  b.asum = reinterpret_cast<int*>(at(6));
  b.p1 = at(7);
  b.a2 = reinterpret_cast<int8_t*>(at(8));
  b.peaks = reinterpret_cast<float*>(at(9));
  b.sums = reinterpret_cast<int*>(at(10));
  b.p2 = at(11);
  return b;
}

static int adaptive_warps(int64_t pairs, int64_t k2) {
  if (pairs <= 128) return 32;
  return k2 >= 4096 ? 16 : 8;
}

static void validate_common(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& table,
                            int64_t rot_in, int64_t inner, int64_t act, double gate_limit, double up_limit, bool blocks,
                            int64_t m, int64_t d, int64_t n, int64_t topk) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16, "x must be a contiguous bf16 CUDA matrix");
  TORCH_CHECK(ids.is_contiguous() && ids.dim() == 2 && ids.size(0) == m && (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong), "ids must be contiguous int32 or int64 [tokens, topk]");
  TORCH_CHECK(weights.is_contiguous() && weights.sizes() == ids.sizes() && (weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kBFloat16), "weights must be contiguous float32 or bf16 [tokens, topk]");
  TORCH_CHECK(table.scalar_type() == at::kLong && table.is_contiguous() && table.numel() % 12 == 0 && n >= 1 && n <= kRouteThreads, "expert table must be int64, 12 per expert, at most 1024 experts");
  TORCH_CHECK(d % 128 == 0 && inner % 64 == 0 && inner <= 8192 && m * topk < (int64_t(1) << 24) && (!blocks || inner % 128 == 0), "unsupported expert shape");
  TORCH_CHECK(act == 0 || act == 3 || ((act == 1 || act == 2) && gate_limit > 0 && up_limit > 0) || (act == 4 && up_limit > 0), "bad activation");
  TORCH_CHECK(rot_in >= 1 && rot_in <= 32768 && (rot_in & (rot_in - 1)) == 0 && d % rot_in == 0, "bad input rotation");
}

static Pairs make_pairs(const at::Tensor& ids, const ExpertPlan& plan, const ExpertBuffers& B) {
  return Pairs{ids.data_ptr(), ids.scalar_type() == at::kLong, int(plan.pairs), int(plan.topk), int(plan.n), plan.rows, plan.max_tiles,
               B.sorted, B.place, B.tiles, B.counts};
}

static Product make_product(const ExpertPlan& plan, const ExpertMat* T, void* keep, const int8_t* a, const float* peaks,
                            const int* sums, int64_t out, int64_t k_pad, bool by_token, int slices) {
  Product X{T, a, nullptr, nullptr, peaks, sums, int(out), int(k_pad), slices, int((out + kCols - 1) / kCols),
            by_token, int(plan.parts), plan.blocks ? int(k_pad / 128) : 1};
  if (slices == 1) X.done = reinterpret_cast<__nv_bfloat16*>(keep);
  else X.partial = reinterpret_cast<int*>(keep);
  return X;
}

static void launch_multiply(const ExpertPlan& plan, const Product& X, const Pairs& P, cudaStream_t stream) {
  const unsigned grid = plan.max_tiles * X.blocks * X.slices;
  auto run = [&](auto b) {
    constexpr bool Bv = decltype(b)::value;
    if (plan.rows == 8) {
      if (plan.kt3) {
        if (plan.small_lb4) multiply_experts_small<8, 4><<<grid, 32 * kWarps, 0, stream>>>(P, X);
        else multiply_experts_small<8><<<grid, 32 * kWarps, 0, stream>>>(P, X);
      } else multiply_experts<8, Bv><<<grid, 32 * kWarps, 0, stream>>>(P, X);
    } else if (plan.rows == 16) {
      if (plan.kt3) {
        if (plan.small_lb4) multiply_experts_small<16, 4><<<grid, 32 * kWarps, 0, stream>>>(P, X);
        else multiply_experts_small<16><<<grid, 32 * kWarps, 0, stream>>>(P, X);
      } else multiply_experts<16, Bv><<<grid, 32 * kWarps, 0, stream>>>(P, X);
    } else {
      auto many = [&](auto r) {
        constexpr int R = decltype(r)::value;
        constexpr int big = R > 64 ? std::max<int>(R * kCols * 4, Bv ? sizeof(TwoBlocks<R>) : 0) : 0;
        constexpr int extra = R > 64 ? big : Bv ? sizeof(TwoBlocks<R>) : 0;
        if (extra > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(multiply_experts<R, Bv>, cudaFuncAttributeMaxDynamicSharedMemorySize, extra));
        multiply_experts<R, Bv><<<grid, 32 * kWarps, extra, stream>>>(P, X);
      };
      plan.rows == 32 ? many(std::integral_constant<int, 32>{}) : plan.rows == 64 ? many(std::integral_constant<int, 64>{}) : many(std::integral_constant<int, 128>{});
    }
  };
  plan.blocks ? run(std::true_type{}) : run(std::false_type{});
}

static void launch_up_activate(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& table,
                               const at::Tensor& sign_in, int64_t rot_in, int64_t act, double gate_limit, double up_limit,
                               const ExpertPlan& plan, const ExpertBuffers& B) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* T = reinterpret_cast<const ExpertMat*>(table.data_ptr());
  Pairs P = make_pairs(ids, plan, B);
  if (plan.fuse_route) {
    route_and_convert(P, x, sign_in, rot_in, B.a, B.amax, B.asum);
  } else {
    route<<<1, kRouteThreads, 0, stream>>>(P);
    convert_input_into(x, sign_in, rot_in, plan.blocks, B.a, B.amax, B.asum);
  }
  const Activation activation{int(act), float(gate_limit), float(up_limit)};
  Product up = make_product(plan, T, B.p1, B.a, B.amax, B.asum, plan.out_up, plan.padded_d, true, plan.slices_up);
  launch_multiply(plan, up, P, stream);
  int aw = plan.pairs <= 128 ? 32 : kWarps;
  if (plan.adaptive && act == 4) aw = adaptive_warps(plan.pairs, plan.k2);
  if (plan.act_warps_arg && !plan.blocks) aw = plan.act_warps_arg;  // the override is a FITQ 1.0 knob
  const size_t smem = size_t(up.blocks) * kCols * 4;
  auto act_up = [&](auto warps, auto b) {
    constexpr int AW = decltype(warps)::value;
    constexpr bool Bv = decltype(b)::value;
    C10_CUDA_CHECK(cudaFuncSetAttribute(activate<AW, Bv>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 8192));
    activate<AW, Bv><<<plan.pairs, 32 * AW, smem, stream>>>(P, up, activation, T, B.amax, B.asum, int(plan.k2), B.a2, B.peaks, B.sums);
  };
  auto act_any = [&](auto b) {
    switch (aw) {
      case 4: act_up(std::integral_constant<int, 4>{}, b); break;
      case 8: act_up(std::integral_constant<int, 8>{}, b); break;
      case 16: act_up(std::integral_constant<int, 16>{}, b); break;
      default: act_up(std::integral_constant<int, 32>{}, b); break;
    }
  };
  plan.blocks ? act_any(std::true_type{}) : act_any(std::false_type{});
}

static Product launch_down_multiply(const at::Tensor& ids, const at::Tensor& table, const ExpertPlan& plan,
                                    const ExpertBuffers& B) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* T = reinterpret_cast<const ExpertMat*>(table.data_ptr());
  Pairs P = make_pairs(ids, plan, B);
  Product dn = make_product(plan, T, B.p2, B.a2, B.peaks, B.sums, plan.d, plan.k2, false, plan.slices_dn);
  launch_multiply(plan, dn, P, stream);
  return dn;
}

static void launch_down_last(const at::Tensor& weights, const at::Tensor& ids, const ExpertPlan& plan,
                             const ExpertBuffers& B, const Product& dn, __nv_bfloat16* out_ptr) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  Pairs P = make_pairs(ids, plan, B);
  const unsigned grid = (plan.m * dn.blocks + kWarps - 1) / kWarps;
  auto last = [&](const auto* w) {
    using W = std::remove_const_t<std::remove_pointer_t<decltype(w)>>;
    if (dn.done) add_up<W><<<grid, 32 * kWarps, 0, stream>>>(P, dn, w, plan.m, out_ptr);
    else if (plan.blocks) combine<W, true><<<plan.m * dn.blocks, 32 * kWarps, 0, stream>>>(P, dn, B.peaks, B.sums, w, plan.m, out_ptr);
    else combine<W, false><<<plan.m * dn.blocks, 32 * kWarps, 0, stream>>>(P, dn, B.peaks, B.sums, w, plan.m, out_ptr);
  };
  if (weights.scalar_type() == at::kFloat) last(static_cast<const float*>(weights.data_ptr()));
  else last(reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

at::Tensor experts(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in, int64_t rot_in, int64_t inner,
                   int64_t act, double gate_limit, double up_limit, bool blocks) {
  const int64_t m = x.size(0), d = x.size(1), n = table.numel() / 12, topk = ids.dim() == 2 ? ids.size(1) : 0;
  validate_common(x, ids, weights, table, rot_in, inner, act, gate_limit, up_limit, blocks, m, d, n, topk);
  if (!m) return at::empty_like(x);
  const c10::cuda::CUDAGuard guard(x.device());
  const auto ints = x.options().dtype(at::kInt);
  const ExpertPlan plan = make_plan(m, d, inner, topk, n, act, blocks, 0, 0, 0, 0);
  // The baseline path keeps the original per-call allocations (measured by the P1 microbench).
  auto sorted = at::empty({plan.pairs}, ints), place = at::empty({plan.pairs}, ints),
       tiles = at::empty({plan.max_tiles, 4}, ints), counts = at::empty({1}, ints);
  auto a = at::empty({m, plan.padded_d}, x.options().dtype(at::kChar));
  auto amax = at::empty({blocks ? m * (d / 128) : m}, x.options().dtype(at::kFloat));
  auto asum = at::empty({m}, ints);
  auto p1 = plan.slices_up == 1 ? at::empty({plan.pairs, plan.out_up}, x.options()) : at::empty({plan.slices_up, plan.pairs, plan.out_up}, ints);
  auto a2 = at::empty({plan.pairs, plan.k2}, x.options().dtype(at::kChar));
  auto peaks = at::empty({blocks ? plan.pairs * (plan.k2 / 128) : plan.pairs}, x.options().dtype(at::kFloat));
  auto sums = at::empty({plan.pairs}, ints);
  ExpertBuffers B{};
  B.sorted = sorted.data_ptr<int>(); B.place = place.data_ptr<int>();
  B.tiles = reinterpret_cast<int4*>(tiles.data_ptr()); B.counts = counts.data_ptr<int>();
  B.a = a.data_ptr<int8_t>(); B.amax = amax.data_ptr<float>(); B.asum = asum.data_ptr<int>();
  B.p1 = p1.data_ptr(); B.a2 = a2.data_ptr<int8_t>(); B.peaks = peaks.data_ptr<float>(); B.sums = sums.data_ptr<int>();
  B.p2 = nullptr;
  launch_up_activate(x, ids, table, sign_in, rot_in, act, gate_limit, up_limit, plan, B);
  // The activate kernels are enqueued on this stream and the gate_up result is
  // never read again: release it before allocating the down result so the
  // allocator can reuse the block (peak transient drops ~54 MiB at M=2048).
  p1 = at::Tensor();
  auto p2 = plan.slices_dn == 1 ? at::empty({plan.pairs, d}, x.options()) : at::empty({plan.slices_dn, plan.pairs, d}, ints);
  B.p2 = p2.data_ptr();
  Product dn = launch_down_multiply(ids, table, plan, B);
  // The down kernels read a2 on this same stream; once enqueued, release it too.
  a2 = at::Tensor();
  auto out = at::empty({m, d}, x.options());
  launch_down_last(weights, ids, plan, B, dn, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  return out;
}

int64_t experts_workspace_bytes(int64_t m, int64_t d, int64_t inner, int64_t topk, int64_t n, int64_t act, bool blocks,
                                 int64_t flags, int64_t act_warps, int64_t slice_target, int64_t rows_override) {
  TORCH_CHECK(m >= 0 && d > 0 && inner > 0 && topk >= 0 && n > 0 && n <= kRouteThreads, "bad experts workspace shape");
  TORCH_CHECK(d % 128 == 0 && inner % 64 == 0 && inner <= 8192 && m * topk < (int64_t(1) << 24) && (!blocks || inner % 128 == 0), "unsupported expert shape");
  const ExpertPlan plan = make_plan(m, d, inner, topk, n, act, blocks, flags, act_warps, slice_target, rows_override);
  return int64_t(plan.total);
}

at::Tensor experts_variant(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in,
                           int64_t rot_in, int64_t inner, int64_t act, double gate_limit, double up_limit, bool blocks,
                           int64_t flags, int64_t act_warps, int64_t slice_target, int64_t rows_override,
                           at::Tensor out, at::Tensor workspace) {
  const int64_t m = x.size(0), d = x.size(1), n = table.numel() / 12, topk = ids.dim() == 2 ? ids.size(1) : 0;
  validate_common(x, ids, weights, table, rot_in, inner, act, gate_limit, up_limit, blocks, m, d, n, topk);
  if (!m) {
    if (flags & kExpertAllocOut) return at::empty_like(x);
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) == m && out.size(1) == d,
                "out must be a contiguous bf16 CUDA [m, d] tensor");
    return out;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const ExpertPlan plan = make_plan(m, d, inner, topk, n, act, blocks, flags, act_warps, slice_target, rows_override);
  at::Tensor result;
  if (flags & kExpertAllocOut) {
    result = at::empty({m, d}, x.options());
  } else {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) == m && out.size(1) == d,
                "out must be a contiguous bf16 CUDA [m, d] tensor");
    result = out;
  }
  TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.scalar_type() == at::kByte && workspace.device() == x.device(),
              "workspace must be a contiguous uint8 CUDA tensor on x's device");
  TORCH_CHECK(size_t(workspace.numel()) >= plan.total, "workspace too small: need ", plan.total, " bytes, got ", workspace.numel());
  ExpertBuffers B = carve(workspace.data_ptr<uint8_t>(), plan);
  launch_up_activate(x, ids, table, sign_in, rot_in, act, gate_limit, up_limit, plan, B);
  Product dn = launch_down_multiply(ids, table, plan, B);
  launch_down_last(weights, ids, plan, B, dn, reinterpret_cast<__nv_bfloat16*>(result.data_ptr()));
  return result;
}

}  // namespace fitqk
