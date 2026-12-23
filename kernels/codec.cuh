// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 tile decoding for sm_80 int8 tensor cores, written from FORMAT.md section 6.
//
// A tile is 16 output rows x 16 inputs, stored as 64 steps of 4 consecutive inputs. The B operand of
// mma.m16n8k32 gives lane l the inputs 4*(l&3)..+3 of output l>>2, which is exactly step l of a tile (and step
// 32+l for outputs 8..15). So every lane decodes the same two steps of every tile: word indices and shifts are
// constants of the lane, computed once, and the inner loop has no address arithmetic beyond the tile pointer.
//
// Memory layout ("quads"): at load time four tiles that are neighbours along the inputs are interleaved word by word,
// [word][tile 0..3]. One 16-byte load then serves a lane for all four tiles (two tensor-core steps), and the lanes of a
// warp together read whole 128-byte cache lines. Same size as in the file; inputs are padded to a multiple of 64.
#pragma once
#include <cstdint>
#ifndef FITQK_AHEAD
#define FITQK_AHEAD 1
#endif

namespace fitqk {

enum Code : int { T2 = 0, T2P5, T3, T3P5, T4, T5, T6, PLAIN8, NUM_CODES };

template <int C> struct Spec;
#define FITQK_SPEC(C, KS, WC, FINE, SC, DELTA, C256) \
  template <> struct Spec<C> { static constexpr int ks = KS, wc = WC, fine = FINE, sc = SC, delta = DELTA, \
                               words = WC + 16 * FINE / 2, c256 = C256, L = (C == T3P5 ? 24 : 32); }
FITQK_SPEC(T2, 8, 16, 0, 1, 0, 32347);
FITQK_SPEC(T2P5, 10, 20, 0, 1, 0, 32347);
FITQK_SPEC(T3, 12, 24, 0, 1, 0, 32347);
FITQK_SPEC(T3P5, 6, 12, 2, 1, 4, 5376);
FITQK_SPEC(T4, 8, 16, 2, 1, 4, 7296);
FITQK_SPEC(T5, 8, 16, 3, 4, 7, 29312);
FITQK_SPEC(T6, 8, 16, 4, 4, 3, 28800);
#undef FITQK_SPEC

__host__ __device__ inline int centre256(int code) {
  return code <= T3 ? 32347 : code == T3P5 ? 5376 : code == T4 ? 7296 : code == T5 ? 29312 : code == T6 ? 28800 : 32768;
}
__host__ __device__ inline int tile_words(int code) {
  constexpr int w[8] = {16, 20, 24, 28, 32, 40, 48, 64};
  return w[code];
}

// Where one step of a tile lives. Built once per lane.
template <int C> struct Step {
  using S = Spec<C>;
  int hi, lo, shift, f0, f1, fs0, fs1;
  uint32_t k0, k1;

  __device__ __forceinline__ explicit Step(int t) {
    constexpr uint32_t A3[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    constexpr uint32_t A0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    constexpr uint32_t A1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int phase = t & 3;
    k0 = S::fine ? A0[phase] : A3[phase];
    k1 = A1[phase];
    int bit = (t + 1) * S::ks - S::L;
    if (bit < 0) bit += 32 * S::wc;
    hi = bit >> 5;
    lo = hi + 1 == S::wc ? 0 : hi + 1;
    shift = bit & 31;
    f0 = f1 = fs0 = fs1 = 0;
    if constexpr (S::fine == 2) { f0 = S::wc + (t >> 2); fs0 = 2 * phase; }
    if constexpr (S::fine == 4) { f0 = S::wc + (t >> 1); fs0 = 4 * (t & 1); }
    if constexpr (S::fine == 3) {  // steps 6 and 7 of each group gather their bits from two words
      const int g = S::wc + 3 * (t >> 3), s = t & 7;
      f0 = g + (s < 6 ? s >> 1 : s - 6);
      f1 = g + (s < 6 ? s >> 1 : s - 5);
      fs0 = s < 6 ? 3 * (s & 1) : s;             // s=6: u0>>6, s=7: u1>>7
      fs1 = s < 6 ? 0 : s == 6 ? 4 : 5;          // s=6: u1>>4, s=7: u2>>5
    }
  }

  struct Raw { uint4 hi, lo, f0, f1; };
  __device__ __forceinline__ Raw load(const uint4* quad) const {
    Raw r{};
    r.hi = quad[hi];
    r.lo = quad[lo];
    if constexpr (S::fine != 0) r.f0 = quad[f0];
    if constexpr (S::fine == 3) r.f1 = quad[f1];
    return r;
  }

  // Four weights as packed bytes.
  __device__ __forceinline__ uint32_t decode(uint32_t whi, uint32_t wlo, uint32_t wf0, uint32_t wf1, uint32_t m0, uint32_t m1) const {
    uint32_t x = __funnelshift_l(wlo, whi, shift);
    if constexpr (S::L == 24) x >>= 8;
    const uint32_t a = x * k0;
    if constexpr (!S::fine) return (a & 0x87878787u) * 0x11u + a;
    uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    if constexpr (C != T3P5) c += (x * k1) & 0x0F0F0F0Fu;
    uint32_t f;
    if constexpr (S::fine == 2) f = (wf0 >> fs0) & 0x03030303u;
    if constexpr (S::fine == 4) f = (wf0 >> fs0) & 0x0F0F0F0Fu;
    if constexpr (S::fine == 3) f = ((wf0 >> fs0) & m0) | ((wf1 >> fs1) & m1);
    return c * S::sc + f * S::delta;
  }
  __device__ __forceinline__ static void masks(int t, uint32_t& m0, uint32_t& m1) {
    const int s = t & 7;
    m0 = s < 6 ? 0x07070707u : s == 6 ? 0x03030303u : 0x01010101u;
    m1 = s < 6 ? 0u : s == 6 ? 0x04040404u : 0x06060606u;
  }
};

__device__ __forceinline__ void copy16(uint4* dst, const uint4* src) {  // memory -> shared memory without passing through registers
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}

// The packed weights of one warp, quad by quad. A lane needs up to four words of each quad, and neighbouring lanes need the same ones.
// Loading them directly requests most bytes twice. Here the lanes copy every word once into shared memory, `AHEAD` quads early, and
// pick theirs there. Only the lanes of one warp share a buffer, so no barrier is needed.
constexpr int kAheadQuads = FITQK_AHEAD, kMaxWords = 48;
struct WarpBuffer { uint4 w[kAheadQuads + 1][kMaxWords]; };

template <int C, class Body>
__device__ __forceinline__ void stream_quads(WarpBuffer& buf, const uint4* w, int q0, int q1, int lane, Body body) {
  constexpr int W = Spec<C>::words, N = kAheadQuads + 1;
  if constexpr (C == T3P5) {  // measured: 5% slower through the buffer
    for (int q = q0; q < q1; ++q) body(q, w + int64_t(q) * W);
    return;
  }
  auto fetch = [&](int q) {
    if (q < q1) {
      uint4* to = buf.w[(q - q0) % N];
      const uint4* from = w + int64_t(q) * W;
      if (lane < W) copy16(to + lane, from + lane);
      if constexpr (W > 32) if (lane + 32 < W) copy16(to + lane + 32, from + lane + 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");  // also when empty: the count of groups stays in step with q
  };
#pragma unroll
  for (int i = 0; i < kAheadQuads; ++i) fetch(q0 + i);
  for (int q = q0; q < q1; ++q) {
    fetch(q + kAheadQuads);
    asm volatile("cp.async.wait_group %0;" :: "n"(kAheadQuads) : "memory");
    __syncwarp();  // every lane's words are in place
    body(q, buf.w[(q - q0) % N]);
    __syncwarp();  // every lane is done with the buffer that the next fetch overwrites
  }
}

}  // namespace fitqk
