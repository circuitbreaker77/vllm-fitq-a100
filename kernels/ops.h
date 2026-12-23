#pragma once
#include <ATen/ATen.h>
namespace fitqk {
at::Tensor linear(at::Tensor x, at::TensorList w, at::TensorList s_row, at::TensorList signs, at::Tensor sign_in, at::IntArrayRef codes,
                  at::ArrayRef<double> units, at::IntArrayRef rot_out, int64_t rot_in, int64_t slices);
at::Tensor experts(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in, int64_t rot_in, int64_t inner,
                   int64_t act, double gate_limit, double up_limit);
void lookup_rows(int64_t fd, int64_t base, int64_t total, const at::Tensor& ids, at::Tensor host_ids, at::Tensor host_rows, at::Tensor host, at::Tensor raw);
void read_rows(int64_t fd, int64_t base, const at::Tensor& ids, at::Tensor out);
}
