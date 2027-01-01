// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
namespace fitqk {
at::Tensor linear(at::Tensor x, at::TensorList w, at::TensorList s_row, at::TensorList signs, at::Tensor sign_in, at::IntArrayRef codes,
                  at::ArrayRef<double> units, at::IntArrayRef rot_out, int64_t rot_in, int64_t slices, bool blocks);
at::Tensor experts(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in, int64_t rot_in, int64_t inner,
                   int64_t act, double gate_limit, double up_limit, bool blocks);
int64_t experts_workspace_bytes(int64_t m, int64_t d, int64_t inner, int64_t topk, int64_t n, int64_t act, bool blocks,
                                 int64_t flags, int64_t act_warps, int64_t slice_target, int64_t rows_override);
at::Tensor experts_variant(at::Tensor x, at::Tensor ids, at::Tensor weights, at::Tensor table, at::Tensor sign_in,
                           int64_t rot_in, int64_t inner, int64_t act, double gate_limit, double up_limit, bool blocks,
                           int64_t flags, int64_t act_warps, int64_t slice_target, int64_t rows_override,
                           at::Tensor out, at::Tensor workspace);
int64_t engram_create(int64_t fd, int64_t data_base, int64_t scale_base, int64_t row_bytes, int64_t total_rows, int64_t cache_bytes);
void engram_destroy(int64_t handle);
at::Tensor engram_counters(int64_t handle);
at::Tensor engram_stats(int64_t handle);
void engram_lookup(int64_t handle, const at::Tensor& ids, const at::Tensor& host_ids, const at::Tensor& stage_data, const at::Tensor& stage_scales, const at::Tensor& raw_data, const at::Tensor& raw_scales, const at::Tensor& ram_table, const at::Tensor& ram_scales);
void v41_store_compressed_records(const at::Tensor& latent, const at::Tensor& positions, const at::Tensor& slots, const at::Tensor& cos_sin, const at::Tensor& cache, int64_t compress_ratio);
void lookup_rows(int64_t fd, int64_t base, int64_t total, const at::Tensor& ids, at::Tensor host_ids, at::Tensor host_rows, at::Tensor host, at::Tensor raw);
void read_rows(int64_t fd, int64_t base, const at::Tensor& ids, at::Tensor out);
std::tuple<at::Tensor, at::Tensor> fp8_queries(at::Tensor q, at::Tensor weights, int64_t padded_heads, double weights_scale, double floor);
void fp8_keys(at::Tensor k, at::Tensor gain, at::Tensor bias, double eps, at::Tensor slots, at::Tensor cache, double floor);
std::tuple<at::Tensor, at::Tensor> fp8_rotated(at::Tensor q, double floor);
void fp8_pooled_keys(at::Tensor k, at::Tensor gate, at::Tensor bias, at::Tensor slots, at::Tensor ring_slots, at::Tensor cache, at::Tensor rings, double floor);
at::Tensor sparse_attention(at::Tensor q, at::Tensor rows, at::Tensor index, at::Tensor counts, at::Tensor sinks, double scale, int64_t values);
at::Tensor low_rank(at::Tensor y, at::Tensor x, at::Tensor p, at::Tensor q, int64_t first);
}
