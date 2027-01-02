// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
// The operations PyTorch sees.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "ops.h"
TORCH_LIBRARY(_fitqk, m) {
  m.def("linear(Tensor x, Tensor[] w, Tensor[] s_row, Tensor[] signs, Tensor sign_in, int[] codes, float[] units, int[] rot_out, int rot_in, int slices=0, bool blocks=False) -> Tensor");
  m.def("experts(Tensor x, Tensor ids, Tensor weights, Tensor table, Tensor sign_in, int rot_in, int inner, int act=0, float gate_limit=0, float up_limit=0, bool blocks=False) -> Tensor");
  m.def("experts_workspace_bytes(int m, int d, int inner, int topk, int n, int act, bool blocks, int flags) -> int");
  m.def("experts_tile_rows(int m, int topk, int n, bool blocks) -> int");
  m.def("experts_variant(Tensor x, Tensor ids, Tensor weights, Tensor table, Tensor sign_in, int rot_in, int inner, int act, float gate_limit, float up_limit, bool blocks, int flags, Tensor(a!) out, Tensor(b!) workspace) -> Tensor");
  m.def("v41_store_compressed_records(Tensor latent, Tensor positions, Tensor slots, Tensor cos_sin, Tensor(a!) cache, int compress_ratio) -> ()");
  m.def("read_rows(int fd, int base, Tensor ids, Tensor(a!) out) -> ()");
  m.def("engram_create(int fd, int data_base, int scale_base, int row_bytes, int total_rows, int cache_bytes) -> int");
  m.def("engram_destroy(int handle) -> ()");
  m.def("engram_counters(int handle) -> Tensor");
  m.def("engram_stats(int handle) -> Tensor");
  m.def("engram_lookup(int handle, Tensor ids, Tensor host_ids, Tensor stage_data, Tensor stage_scales, Tensor(a!) raw_data, Tensor(b!) raw_scales, Tensor ram_table, Tensor ram_scales) -> ()");
  m.def("lookup_rows(int fd, int base, int total, Tensor ids, Tensor host_ids, Tensor host_rows, Tensor host, Tensor(a!) raw) -> ()");
  m.def("fp8_queries(Tensor q, Tensor weights, int padded_heads, float weights_scale, float floor) -> (Tensor, Tensor)");
  m.def("fp8_keys(Tensor k, Tensor gain, Tensor bias, float eps, Tensor slots, Tensor(a!) cache, float floor) -> ()");
  m.def("fp8_rotated(Tensor q, float floor) -> (Tensor, Tensor)");
  m.def("fp8_pooled_keys(Tensor k, Tensor gate, Tensor bias, Tensor slots, Tensor ring_slots, Tensor(a!) cache, Tensor(b!) rings, float floor) -> ()");
  m.def("sparse_attention(Tensor q, Tensor rows, Tensor index, Tensor counts, Tensor sinks, float scale, int values) -> Tensor");
  m.def("low_rank(Tensor y, Tensor x, Tensor p, Tensor q, int first) -> Tensor");
}
TORCH_LIBRARY_IMPL(_fitqk, CPU, m) {
  m.impl("read_rows", &fitqk::read_rows);
}
TORCH_LIBRARY_IMPL(_fitqk, CompositeExplicitAutograd, m) {
  m.impl("experts_workspace_bytes", &fitqk::experts_workspace_bytes);
  m.impl("experts_tile_rows", &fitqk::experts_tile_rows);
  m.impl("engram_create", &fitqk::engram_create);
  m.impl("engram_destroy", &fitqk::engram_destroy);
  m.impl("engram_counters", &fitqk::engram_counters);
  m.impl("engram_stats", &fitqk::engram_stats);
}
TORCH_LIBRARY_IMPL(_fitqk, CUDA, m) { 
  m.impl("v41_store_compressed_records", &fitqk::v41_store_compressed_records);
  m.impl("linear", &fitqk::linear);
  m.impl("experts", &fitqk::experts);
  m.impl("experts_variant", &fitqk::experts_variant);
  m.impl("engram_lookup", &fitqk::engram_lookup);
  m.impl("lookup_rows", &fitqk::lookup_rows);
  m.impl("fp8_queries", &fitqk::fp8_queries);
  m.impl("fp8_keys", &fitqk::fp8_keys);
  m.impl("fp8_rotated", &fitqk::fp8_rotated);
  m.impl("fp8_pooled_keys", &fitqk::fp8_pooled_keys);
  m.impl("sparse_attention", &fitqk::sparse_attention);
  m.impl("low_rank", &fitqk::low_rank);
}
