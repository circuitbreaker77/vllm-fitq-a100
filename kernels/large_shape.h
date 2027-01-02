// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// Block-shape selection for ordinary FITQ matrices above 16 rows.
//
// The wide 128x256 shape halves the number of output blocks but uses 72 KiB
// shared memory per block (two blocks per SM on SM80) and a longer epilogue.
// It is only a win when K is long enough, every matrix is wide enough and its
// estimated cost beats the W=1 shapes by a clear margin.  The relative block
// times are calibrated against 74-SM SM80 cards (CMP 170HX 64GB); ties and near-ties
// prefer W=1, keeping short-K and narrow layers from regressing.
#pragma once

#include <algorithm>
#include <cstdint>

namespace fitqk {

struct LargeShape {
  int rows;
  int w;
};

inline constexpr int64_t kBroadMinK = 2048;
inline constexpr int64_t kBroadMinN = 2048;
inline constexpr double kBroadRound = 1.8;

inline LargeShape choose_large_shape(int64_t rows, int64_t sms, int64_t k, int64_t min_n,
                                     int64_t blocks128, int64_t blocks256) {
  if (sms <= 0) sms = 1;
  auto cost = [&](int r, int64_t blocks, double round) {
    const int64_t row_blocks = (rows + r - 1) / r;
    const double rounds = static_cast<double>(blocks * row_blocks) / static_cast<double>(sms);
    return round * (rounds <= 1.0 ? 1.0 : rounds + 0.5);
  };
  const double few = cost(64, blocks128, 0.5);
  const double base = cost(128, blocks128, 1.0);
  const bool broad_ok = k >= kBroadMinK && min_n >= kBroadMinN && blocks256 > 0;
  const double broad = broad_ok ? cost(128, blocks256, kBroadRound) : 1e30;
  if (broad < base && broad < few) return {128, 2};
  if (base <= few) return {128, 1};
  return {64, 1};
}

}  // namespace fitqk
