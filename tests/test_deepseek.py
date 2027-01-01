# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the DeepSeek-V4.1 FITQ loader/config integration."""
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

from vllm_fitq import loader as fitq_loader  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.quant import FitqLinearMethod  # noqa: E402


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
                "experts": "ffn.experts",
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


def _linear_record(dtype_name: str, shape: tuple[int, int], data: bytes, *, role: str = "exact_misc") -> dict:
    return {"kind": "exact", "dtype": dtype_name, "shape": list(shape), "layer": 0, "role": role}


def _make_ds_synthetic(path: Path) -> None:
    exact = _linear_record("BF16", (2, 2), bytes(8))
    exact_extra = _linear_record("BF16", (2, 2), bytes(8))
    mtp_exact = _linear_record("F32", (2, 2), bytes(16), role="mtp")
    away_exact = _linear_record("BF16", (2, 2), bytes(8))
    table = {
        "kind": "int8row",
        "layer": 1,
        "role": "table",
        "shape": [2, 4],
    }
    _write_container(
        path,
        {
            "layers.0.linear.weight": (exact, {"data": bytes(8)}),
            "layers.0.extra.weight": (exact_extra, {"data": bytes(8)}),
            "mtp.0.linear.weight": (mtp_exact, {"data": bytes(16)}),
            "layers.9.linear.weight": (away_exact, {"data": bytes(8)}),
            "layers.1.engram.embed.weight": (table, {"u8": bytes(8), "scale": bytes(4)}),
        },
    )


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(
            {
                "0": nn.ModuleDict(
                    {
                        "linear": _LinearHolder(),
                        "extra": nn.Linear(2, 2, bias=False),
                    }
                )
            }
        )
        self.loaded: list[str] = []

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            params[name].data.copy_(tensor)
            loaded.add(name)
            self.loaded.append(name)
        return loaded


class _LinearHolder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16))
        self.quant_method = None


class TestDeepSeekLoader(unittest.TestCase):
    def test_target_loader_skips_mtp_table_and_other_pp_stages(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _make_ds_synthetic(path)
            file = FitqFile(str(path))
            model = _FakeModel()
            method = FitqLinearMethod.__new__(FitqLinearMethod)
            method.file = file
            method.names = ["layers.0.linear.weight"]
            method.load = lambda layer: None
            model.layers["0"].linear.quant_method = method
            config = SimpleNamespace(may_unpack=lambda n: True, model_layer=int, edit=None)
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            vllm_config = SimpleNamespace(quant_config=config)
            with mock.patch.object(fitq_loader, "get_current_vllm_config", return_value=vllm_config), \
                 mock.patch.object(fitq_loader, "layers_elsewhere", return_value={9}):
                loader.load_weights(model, SimpleNamespace(model=str(path)))
            self.assertEqual(set(model.loaded), {"layers.0.extra.weight"})
            self.assertEqual(
                {name for name, _ in model.named_parameters()},
                {"layers.0.linear.weight", "layers.0.extra.weight"},
            )

    @unittest.skipUnless(os.environ.get("FITQ_TEST_MODEL_DIR"), "set FITQ_TEST_MODEL_DIR to a model.fitq folder")
    def test_real_model_header_metadata(self) -> None:
        f = FitqFile(os.environ["FITQ_TEST_MODEL_DIR"])
        self.assertTrue(f.tensors)
        self.assertEqual(f.names["layers"], "layers.")
        mtp = [r for r in f.tensors.values() if r.get("role") == "mtp"]
        for rec in mtp:
            self.assertEqual(rec["kind"], "exact")
        tables = [n for n, r in f.tensors.items() if ".engram." in n and r.get("role") == "table"]
        self.assertTrue(tables)
        for name in tables:
            self.assertEqual(f.tensors[name]["kind"], "int8row")
        expert = [r for n, r in f.tensors.items() if n.startswith("layers.") and ".ffn.experts." in n and n.endswith(".gate_up")]
        self.assertTrue(expert)
        self.assertTrue(all(r["kind"] == "packed" for r in expert))


if __name__ == "__main__":
    unittest.main()
