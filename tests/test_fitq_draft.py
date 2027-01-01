# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for separate FITQ DSpark draft mapping and loading."""
from __future__ import annotations

import json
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

from test_deepseek import _write_container  # noqa: E402
from vllm_fitq import deepseek41, loader as fitq_loader  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.quant import FitqConfig, FitqLinearMethod  # noqa: E402
from vllm_fitq.tp_guards import validate_draft_loader_tp  # noqa: E402


def _packed(code: str = "t4", shape=(16, 16)) -> dict:
    return {
        "kind": "packed",
        "code": code,
        "shape": list(shape),
        "layer": -1,
        "role": "mtp",
        "rot_in": 1,
        "rot_out": 1,
        "sign_in": None,
        "parts": {"streams": [0, 4], "s_row": [4, 2 * shape[0]]},
    }


def _exact(shape=(1, 1), dtype="BF16") -> dict:
    itemsize = 4 if dtype == "F32" else 2
    return {
        "kind": "exact",
        "dtype": dtype,
        "shape": list(shape),
        "layer": -1,
        "role": "mtp",
        "parts": {"data": [0, itemsize * shape[0] * shape[1]]},
    }


def _draft_records() -> dict:
    packed = lambda name: (name, (_packed(), {"streams": bytes(4), "s_row": bytes(32)}))
    exact = lambda name, dtype="BF16": (name, (_exact(dtype=dtype), {"data": bytes(4 if dtype == "F32" else 2)}))
    return dict([
        packed("mtp.0.attn.wq_b.weight"),
        packed("mtp.0.attn.wo_b.weight"),
        packed("mtp.0.attn.wo_a.weight"),
        packed("mtp.0.attn.wq_a.weight"),
        packed("mtp.0.attn.wkv.weight"),
        packed("mtp.0.ffn.shared_experts.w1.weight"),
        packed("mtp.0.ffn.shared_experts.w3.weight"),
        packed("mtp.0.ffn.shared_experts.w2.weight"),
        packed("mtp.0.ffn.experts.0.gate_up"),
        packed("mtp.0.ffn.experts.0.down"),
        packed("mtp.0.main_proj.weight"),
        exact("mtp.0.main_norm.weight"),
        exact("mtp.0.attn.attn_sink", "F32"),
    ])


class _HF(SimpleNamespace):
    def get_text_config(self):
        return self


class TestDraftMapping(unittest.TestCase):
    def _config(self, path: Path, *, draft: bool = True):
        cfg = deepseek41.FitqDeepseekV41Config()
        cfg.file = FitqFile(str(path))
        cfg.is_draft_file = draft
        cfg.num_hidden_layers = 40
        return cfg

    def test_draft_base_and_records_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _write_container(path, _draft_records())
            cfg = self._config(path)
            self.assertEqual(cfg._base("model.layers.40.attn.wq_b"), ("mtp.0.attn.", "wq_b"))
            self.assertEqual(cfg._base("model.main_proj"), ("mtp.0.", "main_proj"))
            self.assertIsNone(cfg._base("model.context_wkv_proj"))
            self.assertEqual(
                cfg._records("model.layers.41.ffn.shared_experts.gate_up_proj"),
                ["mtp.1.ffn.shared_experts.w1.weight", "mtp.1.ffn.shared_experts.w3.weight"],
            )
            self.assertEqual(
                cfg._records("model.layers.42.ffn.shared_experts.down_proj"),
                ["mtp.2.ffn.shared_experts.w2.weight"],
            )
            self.assertEqual(
                cfg._records("model.layers.40.attn.fused_wqa_wkv"),
                ["mtp.0.attn.wq_a.weight", "mtp.0.attn.wkv.weight"],
            )
            self.assertEqual(cfg._records("model.layers.40.attn.wo_a"), ["mtp.0.attn.wo_a.weight"])
            self.assertTrue(cfg.may_unpack("mtp.0.attn.wo_a.weight"))

    def test_draft_routed_experts_use_fitq_moe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _write_container(path, _draft_records())
            cfg = self._config(path)

            class FakeRouted:
                moe_config = object()

            with mock.patch.object(deepseek41, "RoutedExperts", FakeRouted), \
                 mock.patch.object(deepseek41, "FitqMoEMethod", side_effect=lambda file, base, moe: ("moe", base)):
                out = cfg.get_quant_method(FakeRouted(), "model.layers.40.ffn.experts.routed_experts")
            self.assertEqual(out, ("moe", "mtp.0.ffn.experts"))

    def test_draft_detection_in_maybe_update_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            draft_path = Path(td) / "draft.fitq"
            _write_container(draft_path, _draft_records())
            hf = _HF(model_type="deepseek_v41", num_hidden_layers=40)
            with mock.patch.object(deepseek41.FitqDeepseekV41Config, "_install_table", lambda self: None):
                cfg = FitqConfig()
                cfg.maybe_update_config(str(draft_path), hf)
            self.assertIsInstance(cfg, deepseek41.FitqDeepseekV41Config)
            self.assertTrue(cfg.is_draft_file)
            self.assertEqual(cfg.num_hidden_layers, 40)

            target_path = Path(td) / "target.fitq"
            _write_container(target_path, {"layers.0.weight": (_exact(), {"data": bytes(2)})})
            with mock.patch.object(deepseek41.FitqDeepseekV41Config, "_install_table", lambda self: None):
                target_cfg = FitqConfig()
                target_cfg.maybe_update_config(str(target_path), hf)
            self.assertFalse(target_cfg.is_draft_file)


class _FakeDraftModel(nn.Module):
    def __init__(self, method) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16))
        self.dummy = nn.Module()
        self.dummy.quant_method = method
        self.loaded: list[str] = []

    def load_weights(self, weights):
        loaded = {"weight"}
        for name, _ in weights:
            self.loaded.append(name)
            loaded.add(name)
        return loaded


class TestDraftLoader(unittest.TestCase):
    def _run(self, *, is_draft: bool, in_checkpoint: bool = False):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            records = {
                "mtp.0.attn.wq_b.weight": (_packed(), {"streams": bytes(4), "s_row": bytes(32)}),
                "mtp.0.attn.wq_a.weight": (_exact(), {"data": bytes(2)}),
            }
            if in_checkpoint:
                records["layers.0.attn_norm.weight"] = (
                    dict(_exact(), role="norms"), {"data": bytes(2)}
                )
            _write_container(path, records)
            file = FitqFile(str(path))
            method = FitqLinearMethod.__new__(FitqLinearMethod)
            method.file = file
            method.names = ["mtp.0.attn.wq_b.weight"]
            method.tp_size = 1
            method.load = lambda module: None
            model = _FakeDraftModel(method)
            config = SimpleNamespace(
                is_draft_file=is_draft,
                may_unpack=lambda name: False,
                model_layer=int,
                edit=None,
            )
            model_config = SimpleNamespace(
                model=str(path),
                hf_config=_HF(model_type="deepseek_v41"),
                runner_type="draft",
            )
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            vllm_config = SimpleNamespace(
                quant_config=config,
                parallel_config=SimpleNamespace(tensor_parallel_size=2),
            )
            with mock.patch.object(fitq_loader, "get_current_vllm_config", return_value=vllm_config), \
                 mock.patch.object(fitq_loader, "layers_elsewhere", return_value=set()), \
                 mock.patch.object(torch.cuda, "is_available", return_value=False):
                loader.load_weights(model, model_config)
            return model.loaded

    def test_separate_fitq_draft_loads_plain_records_on_tp2(self) -> None:
        self.assertEqual(self._run(is_draft=True), ["mtp.0.attn.wq_a.weight"])

    def test_separate_fitq_draft_loads_when_current_config_is_target(self) -> None:
        # Draft weight loading runs outside set_current_vllm_config(draft), so
        # the current config can still be the target's (is_draft_file False).
        self.assertEqual(self._run(is_draft=False), ["mtp.0.attn.wq_a.weight"])

    def test_in_checkpoint_deepseek_draft_still_rejected_on_tp2(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "in-checkpoint DeepSeek V4.1"):
            self._run(is_draft=False, in_checkpoint=True)


if __name__ == "__main__":
    unittest.main()
