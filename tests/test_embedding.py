# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for on-card int8row embeddings and weight-memory byte accounting."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding  # noqa: E402
from vllm_fitq import loader as fitq_loader  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.quant import FitqConfig, FitqEmbeddingMethod, FitqLinearMethod  # noqa: E402


def _write_container(path: Path, records: dict[str, tuple[dict, dict[str, bytes]]]) -> None:
    tensors = {}
    payload = bytearray()
    for name, (meta, parts) in records.items():
        rec = dict(meta)
        rec["parts"] = {}
        for part, data in parts.items():
            while len(payload) % 64:
                payload.append(0)
            offset = len(payload)
            payload += data
            rec["parts"][part] = [offset, len(data)]
        tensors[name] = rec
    header = {
        "format": "FITQ",
        "version": 1,
        "meta": {
            "signature": "0" * 64,
            "names": {
                "embedding": "embed.weight",
                "experts": "experts",
                "head": "head.weight",
                "layers": "layers.",
            },
        },
        "tensors": tensors,
    }
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 64)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sIQ", b"FITQ", 1, len(text)))
        fh.write(text)
        fh.write(payload)


def _embedding_bytes(rows: int, dim: int):
    u8 = torch.arange(rows * dim, dtype=torch.int64).reshape(rows, dim)
    data = ((u8 * 7 + 3) % 256).to(torch.uint8)
    scales = (torch.arange(rows, dtype=torch.float32) * 0.03125 + 0.125).to(torch.float16)
    return data, scales


def _embedding_record(rows: int, dim: int):
    data, scales = _embedding_bytes(rows, dim)
    rec = {"kind": "int8row", "role": "embedding", "layer": -1, "shape": [rows, dim]}
    return rec, {"u8": data.numpy().tobytes(), "scale": scales.numpy().tobytes()}, data, scales


class _Embedding(VocabParallelEmbedding):
    """Duck-typed VocabParallelEmbedding surface for a single synthetic shard."""

    def __init__(self, rows: int, dim: int, start: int, end: int, *, added: int = 0):
        nn.Module.__init__(self)
        self.prefix = "model.embed_tokens"
        self.embedding_dim = dim
        self.org_vocab_size = rows
        self.num_added_embeddings = added
        self.params_dtype = torch.bfloat16
        self.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=end)


class TestFitqEmbeddingMethod(unittest.TestCase):
    def _make(self, rows: int, dim: int, start: int, end: int, *, added: int = 0):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name) / "model.fitq"
        rec, parts, data, scales = _embedding_record(rows, dim)
        _write_container(path, {"embed.weight": (rec, parts)})
        file = FitqFile(str(path))
        layer = _Embedding(rows, dim, start, end, added=added)
        method = FitqEmbeddingMethod(file, "embed.weight")
        layer.quant_method = method
        method.create_weights(
            layer, layer.embedding_dim,
            [layer.shard_indices.org_vocab_end_index - layer.shard_indices.org_vocab_start_index],
            layer.embedding_dim, layer.org_vocab_size, torch.bfloat16,
        )
        return layer, file, data, scales

    def test_tp1_and_tp2_load_rows_and_decode_exactly(self) -> None:
        rows, dim = 8, 6
        full_expected = ((_embedding_bytes(rows, dim)[0].float() - 128.0)
                         * _embedding_bytes(rows, dim)[1].float().unsqueeze(-1)).to(torch.bfloat16)
        for rank, (start, end) in enumerate(((0, 8), (0, 4), (4, 8))):
            with self.subTest(rank=rank):
                layer, file, data, scales = self._make(rows, dim, start, end)
                if start == 0 and end == 8:
                    tp = 1
                else:
                    tp = 2
                self.assertEqual(layer.weight_u8.shape, (end - start, dim))
                self.assertEqual(layer.weight_u8.dtype, torch.uint8)
                self.assertEqual(layer.row_scale.shape, (end - start,))
                self.assertEqual(layer.row_scale.dtype, torch.float16)
                layer.quant_method.load(layer)
                self.assertTrue(torch.equal(layer.weight_u8, data[start:end]))
                self.assertTrue(torch.equal(layer.row_scale, scales[start:end]))
                ids = torch.tensor([[0, min(2, end - start - 1)], [end - start - 1, 1]])
                out = layer.quant_method.embedding(layer, ids)
                self.assertEqual(out.dtype, torch.bfloat16)
                global_ids = ids + start
                self.assertTrue(torch.equal(out, full_expected[global_ids]))
                local_bytes = layer.weight_u8.numel() + layer.row_scale.numel() * 2
                bf16_bytes = (end - start) * dim * 2
                self.assertLess(local_bytes, bf16_bytes)
                self.assertEqual(local_bytes, (end - start) * (dim + 2))
                # The stored row-order is decoded with exactly FitqFile.plain's fp32->bf16 rounding.
                plain = file.plain("embed.weight", "cpu")
                self.assertTrue(torch.equal(out, plain[global_ids]))
                if tp == 2:
                    self.assertEqual((end - start) * (dim + 2), (rows // 2) * (dim + 2))

    def test_config_selects_embedding_only_for_matching_int8row(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name) / "model.fitq"
        rec, parts, _, _ = _embedding_record(8, 6)
        exact = {"kind": "exact", "dtype": "BF16", "shape": [8, 6], "role": "embedding"}
        _write_container(path, {"embed.weight": (rec, parts)})
        cfg = FitqConfig()
        cfg.file = FitqFile(str(path))
        layer = _Embedding(8, 6, 0, 8)
        self.assertIsInstance(cfg.get_quant_method(layer, "model.embed_tokens"), FitqEmbeddingMethod)
        # Added vocabulary falls back to the model's own unquantized embedding path.
        added = _Embedding(8, 6, 0, 8, added=1)
        self.assertIsNone(cfg.get_quant_method(added, "model.embed_tokens"))
        # Shape mismatch is not claimed.
        wrong = _Embedding(9, 6, 0, 9)
        self.assertIsNone(cfg.get_quant_method(wrong, "model.embed_tokens"))
        # Exact stored embeddings keep the existing dequantize-at-load path.
        path2 = Path(td.name) / "exact.fitq"
        _write_container(path2, {"embed.weight": (exact, {"data": bytes(8 * 6 * 2)})})
        cfg2 = FitqConfig()
        cfg2.file = FitqFile(str(path2))
        self.assertIsNone(cfg2.get_quant_method(layer, "model.embed_tokens"))

    def test_loader_reads_int8row_embedding_without_plain_dequant(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name) / "model.fitq"
        rec, parts, data, scales = _embedding_record(8, 6)
        dummy = {"kind": "exact", "dtype": "BF16", "shape": [2, 2], "role": "exact_misc"}
        _write_container(path, {
            "embed.weight": (rec, parts),
            "layers.0.dummy.weight": (dummy, {"data": bytes(8)}),
        })
        file = FitqFile(str(path))
        layer = _Embedding(8, 6, 0, 8)
        method = FitqEmbeddingMethod(file, "embed.weight")
        method.create_weights(layer, 6, [8], 6, 8, torch.bfloat16)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = layer
                self.embed_tokens.quant_method = method
                self.dummy = nn.Module()
                self.dummy.quant_method = FitqLinearMethod(file, ["layers.0.dummy.weight"])
                self.dummy.quant_method.tp_size = 1
                self.dummy.quant_method.load = lambda module: None
                self.plain_seen = []

            def load_weights(self, weights):
                for name, value in weights:
                    self.plain_seen.append(name)
                    if name == "layers.0.extra.weight":
                        pass
                return set()

        model = Model()
        config = FitqConfig()
        config.file = file
        loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
        with mock.patch.object(fitq_loader, "get_current_vllm_config",
                               return_value=SimpleNamespace(quant_config=config)), \
             mock.patch.object(fitq_loader, "layers_elsewhere", return_value=set()):
            loader.load_weights(model, SimpleNamespace(model=str(path)))
        self.assertNotIn("embed.weight", model.plain_seen)
        self.assertTrue(torch.equal(layer.weight_u8, data))
        self.assertTrue(torch.equal(layer.row_scale, scales))
        ids = torch.tensor([0, 7, 3])
        expected = ((data[ids].float() - 128.0) * scales[ids].float().unsqueeze(-1)).to(torch.bfloat16)
        self.assertTrue(torch.equal(method.embedding(layer, ids), expected))


class TestRealHeaderWeightBytes(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FITQ_TEST_MODEL_DIR"), "set FITQ_TEST_MODEL_DIR to a model.fitq folder")
    def test_real_1214_embedding_and_wo_a_bytes(self) -> None:
        f = FitqFile(os.environ["FITQ_TEST_MODEL_DIR"])
        embed_name = f.names["embedding"]
        rec = f.tensors[embed_name]
        self.assertEqual(rec["kind"], "int8row")
        rows, dim = rec["shape"]
        self.assertEqual((rows, dim), (129280, 5120))
        # One copy per card on both PP stages (PP0 target embed + PP1 drafter replica).
        for tp in (1, 2, 4):
            local_rows = rows // tp
            saved = local_rows * dim * 2 - (local_rows * dim + local_rows * 2)
            self.assertEqual(saved, local_rows * (dim * 2 - dim - 2))
        saved_tp2_one_card = (rows // 2) * (dim * 2 - dim - 2)
        self.assertEqual(saved_tp2_one_card, 330_827_520)
        self.assertAlmostEqual(saved_tp2_one_card / 2**30, 0.308107, places=6)
        self.assertAlmostEqual(4 * saved_tp2_one_card / 2**30, 1.232429, places=6)

        # wo_a is packed t4 in the file but loaded as bf16 today; record the exact
        # per-card/stage gap for the documented kernel-work decision.
        wo_name = "layers.0.attn.wo_a.weight"
        wo = f.tensors[wo_name]
        self.assertEqual((wo["kind"], wo["code"]), ("packed", "t4"))
        self.assertEqual(wo["shape"], [8192, 4096])
        stored = sum(size for _, size in wo["parts"].values())
        sign = sum(size for _, size in f.tensors[wo["sign_in"]]["parts"].values())
        local_rows = wo["shape"][0] // 2  # TP2 column shard
        unpacked_per_layer = local_rows * wo["shape"][1] * 2
        packed_per_layer = stored // 2 + sign  # row parts halve, input signs stay width K
        saved_per_card_stage = 20 * (unpacked_per_layer - packed_per_layer)
        self.assertAlmostEqual(saved_per_card_stage / 2**30, 0.468578, places=5)


if __name__ == "__main__":
    unittest.main()
