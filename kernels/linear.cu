// SPDX-License-Identifier: Apache-2.0
// One layer: check the arguments, convert the input once, pick the kernel for the batch size.
#include "layer.cuh"
#include "ops.h"

namespace fitqk {

at::Tensor linear(at::Tensor x, at::TensorList w, at::TensorList s_row, at::TensorList signs, at::Tensor sign_in, at::IntArrayRef codes,
                  at::ArrayRef<double> units, at::IntArrayRef rot_out, int64_t rot_in, int64_t slices, bool blocks) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16, "x must be a contiguous bf16 CUDA matrix");
  const size_t count = w.size();
  TORCH_CHECK(count >= 1 && count <= kMaxMats && s_row.size() == count && signs.size() == count && codes.size() == count && units.size() == count && rot_out.size() == count,
              "one entry per matrix, at most 4");
  const int64_t k = x.size(1), padded = (k + 63) / 64 * 64;
  Layer L{};
  L.count = count;
  L.rows = x.size(0);
  L.parts = blocks ? k / 128 : 1;
  for (size_t i = 0; i < count; ++i) {
    const int64_t n = s_row[i].numel(), bytes = codes[i] == PLAIN8 ? n * padded : n / 16 * (padded / 16) * tile_words(codes[i]) * 4;
    TORCH_CHECK(codes[i] >= 0 && codes[i] < NUM_CODES && n > 0 && n % 16 == 0, "bad matrix");
    TORCH_CHECK(s_row[i].scalar_type() == (blocks ? at::kFloat : at::kHalf), "row scales must be fp32 with activation blocks (FITQ 2.0), else fp16");
    TORCH_CHECK(w[i].is_cuda() && int64_t(w[i].nbytes()) == bytes && reinterpret_cast<uintptr_t>(w[i].data_ptr()) % 16 == 0, "weights are not in quad layout for this input width");
    TORCH_CHECK(rot_out[i] >= 1 && rot_out[i] <= 128 && (rot_out[i] & (rot_out[i] - 1)) == 0 && n % rot_out[i] == 0 && (rot_out[i] == 1 || signs[i].numel() * 32 >= n), "bad output rotation");
    const bool masked = rot_out[i] > 1 && signs[i].numel() * 32 >= 2 * n;
    TORCH_CHECK(!masked || n % 32 == 0, "a matrix with switched-off outputs needs a multiple of 32 outputs");
    L.m[i] = {w[i].data_ptr(), s_row[i].data_ptr(), static_cast<const uint32_t*>(signs[i].data_ptr()),
              float(units[i]), int(codes[i]), int(n), int(k), int(rot_out[i]), L.blocks, int((n + kCols - 1) / kCols), L.width, masked};
    L.blocks += L.m[i].blocks;
    L.width += n;
  }
  if (!L.rows) return at::empty({0, L.width}, x.options());
  const c10::cuda::CUDAGuard guard(x.device());
  const Converted in = convert_input(x, sign_in, rot_in, blocks);
  return L.rows <= 16 ? small_batch(L, in, slices, blocks) : large_batch(L, in, blocks);
}

}  // namespace fitqk
