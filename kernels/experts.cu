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
__device__ int running_sum(int v, int& before, int* scratch) {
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

__global__ void __launch_bounds__(kRouteThreads) route(Pairs P) {
  __shared__ int count[kRouteThreads], next[kRouteThreads], scratch[32];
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

at::Tensor experts(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in, int64_t rot_in, int64_t inner,
                   int64_t act, double gate_limit, double up_limit, bool blocks) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16, "x must be a contiguous bf16 CUDA matrix");
  const int64_t m = x.size(0), d = x.size(1), n = table.numel() / 12, topk = ids.dim() == 2 ? ids.size(1) : 0;
  TORCH_CHECK(ids.is_contiguous() && ids.dim() == 2 && ids.size(0) == m && (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong), "ids must be contiguous int32 or int64 [tokens, topk]");
  TORCH_CHECK(weights.is_contiguous() && weights.sizes() == ids.sizes() && (weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kBFloat16), "weights must be contiguous float32 or bf16 [tokens, topk]");
  TORCH_CHECK(table.scalar_type() == at::kLong && table.is_contiguous() && table.numel() % 12 == 0 && n >= 1 && n <= kRouteThreads, "expert table must be int64, 12 per expert, at most 1024 experts");
  TORCH_CHECK(d % 128 == 0 && inner % 64 == 0 && inner <= 8192 && m * topk < (int64_t(1) << 24) && (!blocks || inner % 128 == 0), "unsupported expert shape");
  TORCH_CHECK(act == 0 || act == 3 || ((act == 1 || act == 2) && gate_limit > 0 && up_limit > 0) || (act == 4 && up_limit > 0), "bad activation");
  const Activation activation{int(act), float(gate_limit), float(up_limit)};
  if (!m) return at::empty_like(x);
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto ints = x.options().dtype(at::kInt);
  // Rows per tile by rows per expert. FITQ 2.0 goes to 32 early: above 16 rows it works block by block.
  const int pairs = m * topk, load = pairs / n, rows = load <= few_limit() ? 8 : load <= (blocks ? 2 : 8) ? 16 : load <= 24 ? 32 : load <= 56 ? 64 : 128;
  const int max_tiles = std::min<int64_t>(pairs, n + pairs / rows);
  auto sorted = at::empty({pairs}, ints), place = at::empty({pairs}, ints), tiles = at::empty({max_tiles, 4}, ints), counts = at::empty({1}, ints);
  Pairs P{ids.data_ptr(), ids.scalar_type() == at::kLong, pairs, int(topk), int(n), rows, max_tiles,
          sorted.data_ptr<int>(), place.data_ptr<int>(), reinterpret_cast<int4*>(tiles.data_ptr()), counts.data_ptr<int>()};
  const auto* T = reinterpret_cast<const ExpertMat*>(table.data_ptr());
  route<<<1, kRouteThreads, 0, stream>>>(P);
  const Converted in = convert_input(x, sign_in, rot_in, blocks);

  auto product = [&](const int8_t* a, const float* peaks, const int* sums, int64_t out, int64_t k, bool by_token, at::Tensor& keep) {
    Product X{T, a, nullptr, nullptr, peaks, sums, int(out), int((k + 63) / 64 * 64), 1, int((out + kCols - 1) / kCols), by_token, activation.parts(), blocks ? int(k / 128) : 1};
    const int busy = std::min<int64_t>(pairs, n) * X.blocks;  // blocks expected to have work
    X.slices = rows > 16 ? 1 : std::max(1, std::min(((blocks ? 100 : 150) + busy - 1) / busy, X.k / 128));
    if (blocks && rows <= 16 && busy > 216 && busy <= 340) X.slices = std::min(2, X.k / 128);  // 2 blocks per SM: a single slice leaves a second round of a few blocks
    if (X.slices == 1) {
      keep = at::empty({pairs, out}, x.options());
      X.done = reinterpret_cast<__nv_bfloat16*>(keep.data_ptr());
    } else {
      keep = at::empty({X.slices, pairs, out}, ints);
      X.partial = keep.data_ptr<int>();
    }
    const unsigned grid = max_tiles * X.blocks * X.slices;
    auto run = [&](auto b) {
      constexpr bool B = decltype(b)::value;
      if (rows == 8) multiply_experts<8, B><<<grid, 32 * kWarps, 0, stream>>>(P, X);
      else if (rows == 16) multiply_experts<16, B><<<grid, 32 * kWarps, 0, stream>>>(P, X);
      else {
        auto many = [&](auto r) {
          constexpr int R = decltype(r)::value;
          constexpr int big = R > 64 ? std::max<int>(R * kCols * 4, B ? sizeof(TwoBlocks<R>) : 0) : 0;  // R > 64: all shared memory is dynamic
          constexpr int extra = R > 64 ? big : B ? sizeof(TwoBlocks<R>) : 0;
          if (extra > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(multiply_experts<R, B>, cudaFuncAttributeMaxDynamicSharedMemorySize, extra));
          multiply_experts<R, B><<<grid, 32 * kWarps, extra, stream>>>(P, X);
        };
        rows == 32 ? many(std::integral_constant<int, 32>{}) : rows == 64 ? many(std::integral_constant<int, 64>{}) : many(std::integral_constant<int, 128>{});
      }
    };
    blocks ? run(std::true_type{}) : run(std::false_type{});
    return X;
  };
  at::Tensor p1, p2;
  const Product up = product(in.a.data_ptr<int8_t>(), in.amax.data_ptr<float>(), in.asum.data_ptr<int>(), activation.parts() * inner, d, true, p1);
  const int k2 = (inner + 63) / 64 * 64;
  auto a2 = at::empty({pairs, k2}, x.options().dtype(at::kChar)), peaks = at::empty({blocks ? int64_t(pairs) * (k2 / 128) : pairs}, x.options().dtype(at::kFloat)), sums = at::empty({pairs}, ints);
  const size_t smem = up.blocks * kCols * 4;
  auto act_up = [&](auto warps, auto b) {
    constexpr int AW = decltype(warps)::value;
    constexpr bool B = decltype(b)::value;
    C10_CUDA_CHECK(cudaFuncSetAttribute(activate<AW, B>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 8192));
    activate<AW, B><<<pairs, 32 * AW, smem, stream>>>(P, up, activation, T, in.amax.data_ptr<float>(), in.asum.data_ptr<int>(), k2, a2.data_ptr<int8_t>(), peaks.data_ptr<float>(), sums.data_ptr<int>());
  };
  auto act_any = [&](auto b) {
    if (pairs <= 128) act_up(std::integral_constant<int, 32>{}, b);
    else act_up(std::integral_constant<int, kWarps>{}, b);
  };
  blocks ? act_any(std::true_type{}) : act_any(std::false_type{});
  const Product dn = product(a2.data_ptr<int8_t>(), peaks.data_ptr<float>(), sums.data_ptr<int>(), d, inner, false, p2);
  auto out = at::empty({m, d}, x.options());
  const unsigned grid = (m * dn.blocks + kWarps - 1) / kWarps;
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto last = [&](const auto* w) {
    using W = std::remove_const_t<std::remove_pointer_t<decltype(w)>>;
    if (dn.done) add_up<W><<<grid, 32 * kWarps, 0, stream>>>(P, dn, w, m, o);
    else if (blocks) combine<W, true><<<m * dn.blocks, 32 * kWarps, 0, stream>>>(P, dn, peaks.data_ptr<float>(), sums.data_ptr<int>(), w, m, o);
    else combine<W, false><<<m * dn.blocks, 32 * kWarps, 0, stream>>>(P, dn, peaks.data_ptr<float>(), sums.data_ptr<int>(), w, m, o);
  };
  if (weights.scalar_type() == at::kFloat) last(static_cast<const float*>(weights.data_ptr()));
  else last(reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace fitqk
