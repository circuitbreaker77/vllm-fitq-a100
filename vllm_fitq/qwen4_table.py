"""Qwen4's n-gram table kept as the file stores it: int8 rows with one fp16 scale each (FORMAT.md 5.3).

On the card by default. With --engram-config '{"disk_offload": true}' the rows stay in the .fitq file and vLLM's own disk
reader fetches the ones each step needs; only the scales (2 bytes per row) are on the card.
"""
import os

import torch
from torch import nn
from vllm.models.qwen4_exp.common import ngram_embedding as nge
from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding

from .fitqfile import FitqFile


def decode(rows, scales, dtype):
    return ((rows.float() - 128.0) * scales.float()).to(dtype)


class FitqDiskTable(Qwen4ExpPLEDiskOffloadEmbedding):
    """vLLM reads the raw rows of a step from the file; the scales are looked up on the card."""

    def bind(self, file: FitqFile, names: list[str]):
        fd = os.open(file.path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        rows = [file.tensors[n]["shape"][0] for n in names]
        if len(set(rows[:-1])) > 1 or sum(rows) != self.org_vocab_size:
            raise ValueError(f"n-gram shards have {sum(rows)} rows, vLLM expects {self.org_vocab_size} in equal shards")
        self._fds = {file.path: fd}
        self._sources = {"weight": (torch.full((len(names),), fd), torch.tensor([file.offset(n, "u8") for n in names]))}
        self._shard_size, self._bound = rows[0], True
        staged, _ = self._planes["weight"]
        # Fixed address: CUDA graphs read this buffer, copy_ids_to_host() refills it before every step.
        self._row_scales = torch.zeros((*staged.shape[:2], 1), dtype=torch.float16, device=staged.device)

    def copy_ids_to_host(self, ids):
        super().copy_ids_to_host(ids)
        self._row_scales[: ids.shape[0]].copy_(nn.functional.embedding(ids, self.weight_scale))

    def staged_rows(self, num_tokens):
        staged, _ = self._planes["weight"]
        return decode(staged[:num_tokens], self._row_scales[:num_tokens], self.params_dtype).flatten(-2)


class FitqRowTable(nge.Qwen4ExpPLEEmbeddingMethod):
    def __init__(self, file: FitqFile, names: list[str]):
        super().__init__()
        self.file, self.names = file, names

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **kwargs):
        disk = type(layer) is Qwen4ExpPLEDiskOffloadEmbedding
        if layer.tp_size != 1 or not (disk or type(layer) is nge.Qwen4ExpPLEDeviceEmbedding):
            raise NotImplementedError("FITQ n-gram table: use --engram-config '{\"cpu_offload\": false}' (card) or "
                                      "'{\"disk_offload\": true}' (SSD), one GPU")
        if disk:
            layer.__class__ = FitqDiskTable  # vLLM picks the class itself; this one adds the row scales
        rows = sum(output_partition_sizes)
        if sum(self.file.tensors[n]["shape"][0] for n in self.names) > rows:
            raise ValueError(f"n-gram table: file has more rows than vLLM's {rows}")
        for name, width, dtype in (("weight", input_size_per_partition, torch.uint8), ("weight_scale", 1, torch.float16)):
            data = torch.empty(rows, 1, dtype=dtype) if name == "weight_scale" else layer.allocate_embedding_weight(rows, width, dtype)
            layer.register_embedding_weight(name, nn.Parameter(data, requires_grad=False), data)

    def load(self, layer):
        at = 0
        for name in self.names:
            rows, dim = self.file.tensors[name]["shape"]
            if not isinstance(layer, FitqDiskTable):
                layer.weight.data[at : at + rows].copy_(self.file.part(name, "u8", torch.uint8, (rows, dim)))
            layer.weight_scale.data[at : at + rows, 0].copy_(self.file.part(name, "scale", torch.float16, (rows,)))
            at += rows
        layer.weight_scale.data[at:].fill_(1)
        if isinstance(layer, FitqDiskTable):
            layer.bind(self.file, self.names)
        else:
            layer.weight.data[at:].fill_(128)  # padding rows decode to zero

    def lookup_dtype(self, layer):
        return layer.params_dtype

    def embedding(self, layer, input_):
        return decode(nn.functional.embedding(input_, layer.weight), nn.functional.embedding(input_, layer.weight_scale),
                      layer.params_dtype)

    def dequantize(self, layer, embeddings, output_dtype):
        return embeddings.to(output_dtype)


def install() -> None:
    """Let vLLM's Qwen4 table ask our config for its format; every other config takes vLLM's own path."""
    from .quant import FitqConfig

    base = nge.Qwen4ExpPLEEmbeddingMethod
    if getattr(base, "_fitq", False):
        return
    original = base.from_quant_config

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        names = quant_config.table_shards(prefix) if isinstance(quant_config, FitqConfig) else []
        return FitqRowTable(quant_config.file, names) if names else original(quant_config, prefix, embedding_dtype)

    base.from_quant_config, base._fitq = staticmethod(from_quant_config), True
