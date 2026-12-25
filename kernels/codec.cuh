// SPDX-License-Identifier: Apache-2.0
// FITQ tile decoding for sm_80 int8 tensor cores, written from FORMAT.md (1.0: section 6, 2.0: sections 2 and 3).
//
// A tile is 16 output rows x 16 inputs, stored as 64 steps of 4 consecutive inputs. The B operand of
// mma.m16n8k32 gives lane l the inputs 4*(l&3)..+3 of output l>>2, which is exactly step l of a tile (and step
// 32+l for outputs 8..15). So every lane decodes the same two steps of every tile: word indices and shifts are
// constants of the lane, computed once, and the inner loop has no address arithmetic beyond the tile pointer.
// Codes whose steps yield 8 or 16 values (FITQ 2.0, below 1.75 bits) work the same way: a lane decodes its four of them.
//
// Memory layout ("quads"): at load time four tiles that are neighbours along the inputs are interleaved word by word,
// [word][tile 0..3]. One 16-byte load then serves a lane for all four tiles (two tensor-core steps), and the lanes of a
// warp together read whole 128-byte cache lines. Same size as in the file; inputs are padded to a multiple of 64.
#pragma once
#include <cstdint>
#include <type_traits>

namespace fitqk {

// Numbering shared with the plugin (KERNEL_CODES in quant.py). FITQ 2.0's fq3p5, fq4 and fq5 are T3P5, T4 and T5.
enum Code : int { T2 = 0, T2P5, T3, T3P5, T4, T5, T6, PLAIN8, FQ0P5, FQ0P75, FQ1, FQ1P25, FQ1P5, FQ1P75, FQ2, FQ2P5, FQ3, FQ4P5, FQ5P5, FQ6, NUM_CODES };
// How the state of a step becomes values.
enum Family : int { SYAV, LINEAR, TERNARY, U4, Q2, Q3, Q4 };

// VALUES: per step. KS: coarse bits per step. WC: words of the coarse stream. C256: 256 * centre.
template <int C> struct Spec;
#define FITQK_SPEC(C, FAMILY, VALUES, KS, WC, FINE, SC, DELTA, C256, STATE) \
  template <> struct Spec<C> { static constexpr int family = FAMILY, per = VALUES / 4, ks = KS, wc = WC, fine = FINE, sc = SC, delta = DELTA, \
                               words = WC + 16 * FINE / 2, c256 = C256, L = STATE; \
                               static constexpr bool second = FAMILY == Q3 || FAMILY == Q4; }
FITQK_SPEC(T2, SYAV, 4, 8, 16, 0, 1, 0, 32347, 32);
FITQK_SPEC(T2P5, SYAV, 4, 10, 20, 0, 1, 0, 32347, 32);
FITQK_SPEC(T3, SYAV, 4, 12, 24, 0, 1, 0, 32347, 32);
FITQK_SPEC(T3P5, Q2, 4, 6, 12, 2, 1, 4, 5376, 24);
FITQK_SPEC(T4, Q3, 4, 8, 16, 2, 1, 4, 7296, 32);
FITQK_SPEC(T5, Q3, 4, 8, 16, 3, 4, 7, 29312, 32);
FITQK_SPEC(T6, Q3, 4, 8, 16, 4, 4, 3, 28800, 32);
FITQK_SPEC(FQ0P5, LINEAR, 16, 8, 4, 0, 1, 0, 384, 32);
FITQK_SPEC(FQ0P75, TERNARY, 16, 12, 6, 0, 1, 0, 256, 32);
FITQK_SPEC(FQ1, U4, 8, 8, 8, 0, 1, 0, 1920, 32);
FITQK_SPEC(FQ1P25, Q2, 8, 10, 10, 0, 1, 0, 3840, 32);
FITQK_SPEC(FQ1P5, Q2, 8, 12, 12, 0, 1, 0, 3840, 32);
FITQK_SPEC(FQ1P75, Q2, 4, 7, 14, 0, 1, 0, 3840, 32);
FITQK_SPEC(FQ2, Q3, 4, 8, 16, 0, 1, 0, 5760, 32);
FITQK_SPEC(FQ2P5, Q3, 4, 10, 20, 0, 1, 0, 5760, 32);
FITQK_SPEC(FQ3, Q2, 4, 8, 16, 1, 1, 8, 4864, 32);
FITQK_SPEC(FQ4P5, Q3, 4, 10, 20, 2, 1, 4, 7296, 32);
FITQK_SPEC(FQ5P5, Q3, 4, 6, 12, 4, 3, 4, 24960, 24);
FITQK_SPEC(FQ6, Q4, 4, 8, 16, 4, 3, 4, 30720, 32);
#undef FITQK_SPEC

__host__ __device__ inline int centre256(int code) {
  switch (code) {
    case T2: case T2P5: case T3: return 32347;
    case T3P5: return 5376;
    case T4: case FQ4P5: return 7296;
    case T5: return 29312;
    case T6: return 28800;
    case FQ0P5: return 384;
    case FQ0P75: return 256;
    case FQ1: return 1920;
    case FQ1P25: case FQ1P5: case FQ1P75: return 3840;
    case FQ2: case FQ2P5: return 5760;
    case FQ3: return 4864;
    case FQ5P5: return 24960;
    case FQ6: return 30720;
    default: return 32768;
  }
}
inline int tile_words(int code) {
  constexpr int w[NUM_CODES] = {16, 20, 24, 28, 32, 40, 48, 64, 4, 6, 8, 10, 12, 14, 16, 20, 24, 36, 44, 48};
  return w[code];
}

// Runs body(code as a constant) for the code of a matrix. B: the matrix is from a FITQ 2.0 file, whose codes differ from those of 1.0.
template <bool B, class Body> __device__ __forceinline__ void with_code(int code, Body body) {
#define FITQK_CASE(C) case C: body(std::integral_constant<int, C>{}); return
  if constexpr (B) {
    switch (code) {
      FITQK_CASE(FQ0P5); FITQK_CASE(FQ0P75); FITQK_CASE(FQ1); FITQK_CASE(FQ1P25); FITQK_CASE(FQ1P5); FITQK_CASE(FQ1P75); FITQK_CASE(FQ2); FITQK_CASE(FQ2P5);
      FITQK_CASE(FQ3); FITQK_CASE(T3P5); FITQK_CASE(T4); FITQK_CASE(FQ4P5); FITQK_CASE(T5); FITQK_CASE(FQ5P5); FITQK_CASE(FQ6);
      default: body(std::integral_constant<int, PLAIN8>{});
    }
  } else {
    switch (code) {
      FITQK_CASE(T2); FITQK_CASE(T2P5); FITQK_CASE(T3); FITQK_CASE(T3P5); FITQK_CASE(T4); FITQK_CASE(T5); FITQK_CASE(T6);
      default: body(std::integral_constant<int, PLAIN8>{});
    }
  }
#undef FITQK_CASE
}

// Where one step of a tile lives. Built once per lane.
template <int C> struct Step {
  using S = Spec<C>;
  int hi, lo, shift, f0, f1, fs0, fs1, part;
  uint32_t k0, k1;

  // quad: which four of the tile's 256 values, in row order.
  __device__ __forceinline__ explicit Step(int quad) {
    constexpr uint32_t A3[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    constexpr uint32_t A0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    constexpr uint32_t A1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int t = quad / S::per, phase = t & 3;
    part = quad % S::per;
    k0 = S::family == SYAV ? A3[phase] : S::per == 2 && S::family == Q2 && part ? A1[phase] : A0[phase];
    if constexpr (S::family == U4) part *= 4;  // from here on a shift
    if constexpr (S::family == LINEAR || S::family == TERNARY) part *= 2;
    k1 = A1[phase];
    int bit = (t + 1) * S::ks - S::L;
    if (bit < 0) bit += 32 * S::wc;
    hi = bit >> 5;
    lo = hi + 1 == S::wc ? 0 : hi + 1;
    shift = bit & 31;
    f0 = f1 = fs0 = fs1 = 0;
    if constexpr (S::fine == 1) { f0 = S::wc + (t >> 3); fs0 = (3 - (t & 7)) & 31; }
    if constexpr (S::fine == 2) { f0 = S::wc + (t >> 2); fs0 = (2 - 2 * phase) & 31; }
    if constexpr (S::fine == 4) { f0 = S::wc + (t >> 1); fs0 = S::delta == 4 ? (2 - 4 * (t & 1)) & 31 : 4 * (t & 1); }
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

  // The step 32 further on, in the second half of the tile: same shifts and multipliers, other words.
  __device__ __forceinline__ Raw load_second(const uint4* quad) const {
    auto turn = [](int x) { return x + S::wc / 2 < S::wc ? x + S::wc / 2 : x - S::wc / 2; };
    Raw r{};
    r.hi = quad[turn(hi)];
    r.lo = quad[turn(lo)];
    if constexpr (S::fine != 0) r.f0 = quad[f0 + 4 * S::fine];
    if constexpr (S::fine == 3) r.f1 = quad[f1 + 4 * S::fine];
    return r;
  }
  __device__ __forceinline__ uint4 decode4(const Raw& r, uint32_t m0, uint32_t m1) const {
    return make_uint4(decode(r.hi.x, r.lo.x, r.f0.x, r.f1.x, m0, m1), decode(r.hi.y, r.lo.y, r.f0.y, r.f1.y, m0, m1), decode(r.hi.z, r.lo.z, r.f0.z, r.f1.z, m0, m1),
                      decode(r.hi.w, r.lo.w, r.f0.w, r.f1.w, m0, m1));
  }

  // Four weights as packed bytes.
  __device__ __forceinline__ uint32_t decode(uint32_t whi, uint32_t wlo, uint32_t wf0, uint32_t wf1, uint32_t m0, uint32_t m1) const {
    uint32_t x = __funnelshift_l(wlo, whi, shift);
    if constexpr (S::L == 24) x >>= 8;
    const uint32_t a = x * k0;
    if constexpr (S::family == SYAV) return (a & 0x87878787u) * 0x11u + a;
    if constexpr (S::family == LINEAR) return (a >> part) & 0x03030303u;
    if constexpr (S::family == TERNARY) return ((a - ((a >> 1) & 0x55555555u)) >> part) & 0x03030303u;
    if constexpr (S::family == U4) return (a >> part) & 0x0F0F0F0Fu;
    // Per byte: low + high nibble = byte - 15 * high nibble.
    uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    if constexpr (S::family == Q3) c += (x * k1) & 0x0F0F0F0Fu;
    if constexpr (S::family == Q4) {
      const uint32_t b = x * k1;
      c += b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    }
    if constexpr (!S::fine) return c;
    if constexpr (S::fine == 1) return c + (__funnelshift_l(wf0, wf0, fs0) & 0x08080808u);  // 8 * f: fs0 turns the bit into place
    if constexpr (S::fine == 2) return c + (__funnelshift_l(wf0, wf0, fs0) & 0x0C0C0C0Cu);  // 4 * f
    if constexpr (S::fine == 4 && S::delta == 4) return c * S::sc + (__funnelshift_l(wf0, wf0, fs0) & 0x3C3C3C3Cu);
    uint32_t f = 0;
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

// The packed weights of one warp, quad by quad. A lane needs up to four words of each quad, and neighbouring lanes need the same ones.
// Loading them directly requests most bytes twice. Here the lanes copy every word once into shared memory, one quad early, and
// pick theirs there. Only the lanes of one warp share a buffer, so no barrier is needed.
constexpr int kMaxWords = 48;
struct WarpBuffer { uint4 w[2][kMaxWords]; };

// The loop below runs 100-150 instructions per quad, half of them decoding, so everything that is constant for a lane is computed before it:
// `keep` stops the compiler from recomputing such values in the loop to save registers, which it does otherwise (177 instead of 108 for t4).
template <class T> __device__ __forceinline__ void keep(T& x) { asm volatile("" : "+r"(x)); }
template <> __device__ __forceinline__ void keep(const uint4*& x) { asm volatile("" : "+l"(x)); }
template <int AT> __device__ __forceinline__ uint4 load_shared(uint32_t from) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from), "n"(AT));
  return v;
}
// Memory -> shared memory without passing through registers.
template <int TO, int FROM> __device__ __forceinline__ void copy16_at(uint32_t dst, const uint4* src) {
  asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;" :: "r"(dst), "l"(src), "n"(TO), "n"(FROM) : "memory");
}

// Calls body(q, x, u, v, odd): x = inputs(q, odd), asked for one quad early like the weights; u, v = weights of outputs 0-7 and 8-15 of the warp's
// tile row. odd (a constant): q - q0 is odd.
template <int C, class Inputs, class Body>
__device__ __forceinline__ void stream_quads(WarpBuffer& buf, const uint4* w, int q0, int q1, int lane, Inputs inputs, Body body) {
  using S = Spec<C>;
  constexpr int W = S::words, SIZE = sizeof(buf.w[0]), HALF = 16 * 4 * S::fine;  // fine words of the second half of a tile
  if (q0 >= q1) return;
  Step<C> t(lane);  // the second half of a tile uses the same shifts and multipliers, half the words further on
  uint32_t m0 = 0, m1 = 0;
  if constexpr (S::fine == 3) { Step<C>::masks(lane, m0, m1); keep(m0); keep(m1); }
  const uint32_t base = uint32_t(__cvta_generic_to_shared(&buf.w[0][0]));
  auto turn = [](int x) { return x + S::wc / 2 < S::wc ? x + S::wc / 2 : x - S::wc / 2; };
  uint32_t hi = base + 16 * t.hi, lo = base + 16 * t.lo, hi2 = base + 16 * turn(t.hi), lo2 = base + 16 * turn(t.lo), f0 = base + 16 * t.f0, f1 = base + 16 * t.f1, to = base + 16 * lane;
  keep(hi); keep(lo); keep(hi2); keep(lo2); keep(to); keep(t.k0); keep(t.shift);
  if constexpr (S::fine != 0) { keep(f0); keep(t.fs0); }
  if constexpr (S::second || S::fine != 0) keep(t.k1);
  if constexpr (S::family == LINEAR || S::family == TERNARY || S::family == U4) keep(t.part);
  if constexpr (S::fine == 3) { keep(f1); keep(t.fs1); }
  const uint4* from = w + int64_t(q0) * W + lane;
  keep(from);
  auto fetch = [&](auto at, bool ok) {
    if (ok) {
      if (lane < W) copy16_at<decltype(at)::value, 0>(to, from);
      if constexpr (W > 32) if (lane + 32 < W) copy16_at<decltype(at)::value + 512, 512>(to, from);
      from += W;
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto use = [&](auto at, int q, const auto& x) {
    constexpr int A = decltype(at)::value;
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();  // every lane's words are in place
    const uint4 a = load_shared<A>(hi), b = load_shared<A>(lo), c = load_shared<A>(hi2), d = load_shared<A>(lo2);
    uint4 e{}, f{}, g{}, h{};
    if constexpr (S::fine != 0) { e = load_shared<A>(f0); g = load_shared<A + HALF>(f0); }
    if constexpr (S::fine == 3) { f = load_shared<A>(f1); h = load_shared<A + HALF>(f1); }
    __syncwarp();  // every lane is done with the buffer
    body(q, x, make_uint4(t.decode(a.x, b.x, e.x, f.x, m0, m1), t.decode(a.y, b.y, e.y, f.y, m0, m1), t.decode(a.z, b.z, e.z, f.z, m0, m1), t.decode(a.w, b.w, e.w, f.w, m0, m1)),
         make_uint4(t.decode(c.x, d.x, g.x, h.x, m0, m1), t.decode(c.y, d.y, g.y, h.y, m0, m1), t.decode(c.z, d.z, g.z, h.z, m0, m1), t.decode(c.w, d.w, g.w, h.w, m0, m1)), std::bool_constant<A != 0>{});
  };
  const std::integral_constant<int, 0> even; const std::integral_constant<int, SIZE> odd;
  fetch(even, true);
  const std::false_type first; const std::true_type second;
  auto x = inputs(q0, first);
  for (int q = q0;;) {
    const auto next = inputs(q + 1, second);
    fetch(odd, q + 1 < q1);
    use(even, q, x);
    if (++q >= q1) break;
    x = inputs(q + 1, first);
    fetch(even, q + 1 < q1);
    use(odd, q, next);
    if (++q >= q1) break;
  }
}

}  // namespace fitqk
