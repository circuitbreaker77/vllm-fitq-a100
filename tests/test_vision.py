# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for DeepSeek-V4.1 vision/aligner TP-aware FITQ loading."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_deepseek import _write_container  # noqa: E402
from vllm_fitq import loader as fitq_loader  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.quant import FitqLinearMethod  # noqa: E402
from vllm_fitq.vision import VisionShard, plan_vision_shard  # noqa: E402


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()


def _exact(value: torch.Tensor, dtype: str = "BF16", role: str = "vision") -> tuple[dict, dict]:
    tensor = value.to(torch.bfloat16 if dtype == "BF16" else torch.float32)
    meta = {
        "kind": "exact",
        "dtype": dtype,
        "shape": list(tensor.shape),
        "layer": -1,
        "role": role,
    }
    return meta, {"data": tensor.contiguous().view(torch.uint8).numpy().tobytes()}


def _int8row(u8: torch.Tensor, scales: torch.Tensor, role: str = "vision") -> tuple[dict, dict]:
    meta = {
        "kind": "int8row",
        "shape": list(u8.shape),
        "layer": -1,
        "role": role,
    }
    parts = {
        "u8": u8.contiguous().numpy().tobytes(),
        "scale": scales.to(torch.float16).contiguous().numpy().tobytes(),
    }
    return meta, parts


def _rand_u8(shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)


def _rand_scales(rows, seed=0):
    gen = torch.Generator().manual_seed(seed + 100)
    return (torch.rand(rows, generator=gen, dtype=torch.float32) * 0.25 + 0.01).to(torch.float16)


def _make_file(path: Path) -> FitqFile:
    h = 4  # vision hidden
    qkv_rows = 3 * h  # 4 heads x 1 head_dim, q/k/v
    records = {
        "layers.0.dummy.weight": (
            {"kind": "exact", "dtype": "BF16", "shape": [2, 2], "layer": 0, "role": "exact_misc"},
            {"data": bytes(8)},
        ),
        "vision.blocks.0.attn.wqkv.weight": _int8row(_rand_u8((qkv_rows, h), 1), _rand_scales(qkv_rows, 1)),
        "vision.blocks.0.attn.wqkv.bias": _exact(torch.arange(qkv_rows, dtype=torch.float32) / 10),
        "vision.blocks.0.attn.wo.weight": _int8row(_rand_u8((h, h), 2), _rand_scales(h, 2)),
        "vision.blocks.0.attn.wo.bias": _exact(torch.arange(h, dtype=torch.float32) / 3),
        "vision.blocks.0.mlp.w1.weight": _int8row(_rand_u8((2 * h, h), 3), _rand_scales(2 * h, 3)),
        "vision.blocks.0.mlp.w2.weight": _int8row(_rand_u8((h, h), 4), _rand_scales(h, 4)),
        "vision.blocks.0.norm1.weight": _exact(torch.ones(h)),
        "vision.patch_embed.proj.weight": _int8row(_rand_u8((h, 6), 5), _rand_scales(h, 5)),
        "vision.patch_embed.proj.bias": _exact(torch.zeros(h)),
        "aligner.w1.weight": _int8row(_rand_u8((h, 6), 6), _rand_scales(h, 6)),
        "aligner.w1.bias": _exact(torch.full((h,), 0.25)),
        "aligner.w2.weight": _int8row(_rand_u8((h, h), 7), _rand_scales(h, 7)),
        "aligner.w2.bias": _exact(torch.full((h,), -0.5)),
        "image_start": _exact(torch.arange(h, dtype=torch.float32) / 7),
        "image_end": _exact(torch.full((h,), 0.5)),
        "image_newline": _exact(torch.full((h,), -0.25)),
    }
    _write_container(path, records)
    return FitqFile(str(path))


class _QKV(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.tp_size, self.tp_rank = 2, rank
        self.total_num_heads, self.total_num_kv_heads = 4, 4
        self.head_size = self.v_head_size = 1
        self.num_kv_head_replicas = 1
        self.shard_ids = ("q", "k", "v")
        self.weight = nn.Parameter(torch.empty((6, 4), dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.empty((6,), dtype=torch.bfloat16))


class _Row(nn.Module):
    def __init__(self, rank: int, *, bias: bool = True):
        super().__init__()
        self.tp_size, self.tp_rank = 2, rank
        self.input_size, self.input_size_per_partition = 4, 2
        self.output_size = self.output_size_per_partition = 4
        self.input_is_parallel = True
        self.weight = nn.Parameter(torch.empty((4, 2), dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.empty((4,), dtype=torch.bfloat16))


class _Merged(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.tp_size, self.tp_rank = 2, rank
        self.output_sizes = [4, 4]
        self.shard_ids = (0, 1)
        self.padding_size = 0
        self.weight = nn.Parameter(torch.empty((4, 4), dtype=torch.bfloat16))


class _Column(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.tp_size, self.tp_rank = 2, rank
        self.output_size, self.output_size_per_partition = 4, 2
        self.gather_output = False
        self.weight = nn.Parameter(torch.empty((2, 6), dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.empty((2,), dtype=torch.bfloat16))


class _Replicated(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((4, 6), dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.empty((4,), dtype=torch.bfloat16))


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((4,), dtype=torch.bfloat16))


class _Block(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.attn = nn.Module()
        self.attn.wqkv = _QKV(rank)
        self.attn.wo = _Row(rank)
        self.mlp = nn.Module()
        self.mlp.w1 = _Merged(rank)
        self.mlp.w2 = _Row(rank, bias=False)
        self.norm1 = _Norm()


class _Vision(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(rank)])
        self.patch_embed = nn.Module()
        self.patch_embed.proj = _Replicated()


class _Aligner(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.w1 = _Column(rank)
        self.w2 = _Row(rank)


def _model_config(path: Path, *, mm=None):
    hf = SimpleNamespace(
        model_type="deepseek_v41",
        vision_n_layers=2,
        vision_n_heads=4,
        vision_dim=4,
        image_token_id=129264,
    )
    return SimpleNamespace(
        model=str(path),
        hf_config=hf,
        multimodal_config=mm,
        supports_multimodal_inputs=True,
        runner_type="generate",
    )


def _active_model(rank: int):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = _Vision(rank)
            self.aligner = _Aligner(rank)
            self.image_start = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.image_end = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.image_newline = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.dummy = nn.Module()
            self.dummy.weight = nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16))
            self.loaded = []

        def load_weights(self, weights):
            loaded = set()
            for name, _ in weights:
                self.loaded.append(name)
                loaded.add(name)
            return loaded

    return Model()


def _no_tower_model():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = nn.Module()
            self.aligner = nn.Module()
            with torch.device("meta"):
                self.image_start = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.image_end = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.image_newline = nn.Parameter(torch.empty((4,), dtype=torch.float32))
            self.dummy = nn.Module()
            self.dummy.weight = nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16))
            self.loaded = []

        def load_weights(self, weights):
            loaded = set()
            for name, _ in weights:
                self.loaded.append(name)
                loaded.add(name)
            return loaded

    return Model()


def _attach_dummy_method(model, file: FitqFile):
    method = FitqLinearMethod.__new__(FitqLinearMethod)
    method.file = file
    method.names = ["layers.0.dummy.weight"]
    method.tp_size = 2
    method.load = lambda module: None
    model.dummy.quant_method = method


def _run_loader(model, config, file, parallel):
    config_obj = SimpleNamespace(
        quant_config=SimpleNamespace(may_unpack=lambda name: True, model_layer=int, edit=None),
        parallel_config=parallel,
    )
    loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
    with mock.patch.object(fitq_loader, "get_current_vllm_config", return_value=config_obj), \
         mock.patch.object(fitq_loader, "validate_vision_tp") as validate_vision, \
         mock.patch.object(torch.cuda, "is_available", return_value=False):
        loader.load_weights(model, config)
    return validate_vision


def _expected_slice(full: torch.Tensor, plan: VisionShard) -> torch.Tensor:
    if plan.row_ranges is not None:
        if len(plan.row_ranges) == 1:
            start, end = plan.row_ranges[0]
            full = full[start:end]
        else:
            full = torch.cat(
                [full[start:end] for start, end in plan.row_ranges], dim=0
            )
    if plan.col_range is not None:
        start, end = plan.col_range
        full = full[:, start:end]
    return full


class TestVisionPlanning(unittest.TestCase):
    def test_qkv_merged_column_row_plans(self) -> None:
        qkv = _QKV(1)
        self.assertEqual(
            plan_vision_shard(qkv, "vision.blocks.0.attn.wqkv.weight", (12, 4), (6, 4)),
            VisionShard(row_ranges=((2, 4), (6, 8), (10, 12))),
        )
        merged = _Merged(0)
        self.assertEqual(
            plan_vision_shard(merged, "vision.blocks.0.mlp.w1.weight", (8, 4), (4, 4)),
            VisionShard(row_ranges=((0, 2), (4, 6))),
        )
        row = _Row(1)
        self.assertEqual(
            plan_vision_shard(row, "aligner.w2.weight", (4, 4), (4, 2)),
            VisionShard(col_range=(2, 4)),
        )
        self.assertEqual(
            plan_vision_shard(row, "aligner.w2.bias", (4,), (4,)),
            VisionShard(),
        )
        column = _Column(1)
        self.assertEqual(
            plan_vision_shard(column, "aligner.w1.weight", (4, 6), (2, 6)),
            VisionShard(row_ranges=((2, 4),)),
        )
        self.assertEqual(
            plan_vision_shard(column, "aligner.w1.bias", (4,), (2,)),
            VisionShard(row_ranges=((2, 4),)),
        )
        # Unknown shape/module stays on the model's own loader.
        self.assertIsNone(
            plan_vision_shard(row, "aligner.w2.weight", (4, 5), (4, 2))
        )
        self.assertIsNone(
            plan_vision_shard(_Replicated(), "vision.extra.weight", (4, 5), (4, 4))
        )


class TestVisionLoader(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = Path(self._td.name) / "model.fitq"
        self.file = _make_file(self.path)
        self.config = _model_config(self.path)
        self.parallel = SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2)

    def test_tp2_ranks_load_only_local_vision_slices_and_cast_image_start(self) -> None:
        expected = {
            name: self.file.plain(name, "cpu")
            for name in self.file.tensors
            if name.startswith(("vision.", "aligner.", "image_"))
        }
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = _active_model(rank)
                _attach_dummy_method(model, self.file)
                validate_vision = _run_loader(
                    model, self.config, self.file, self.parallel
                )
                validate_vision.assert_called_once()
                self.assertEqual(model.loaded, [])
                self.assertTrue(all(
                    name not in model.loaded
                    for name in self.file.tensors
                    if name.startswith(("vision.", "aligner.", "image_"))
                ))
                params = dict(model.named_parameters())
                for name, full in expected.items():
                    parent = name.rpartition(".")[0]
                    module = dict(model.named_modules()).get(parent, model)
                    plan = plan_vision_shard(module, name, full.shape, params[name].shape)
                    self.assertIsNotNone(plan, name)
                    want = _expected_slice(full, plan).to(params[name].dtype)
                    self.assertTrue(
                        torch.equal(params[name].data, want), f"{name} rank {rank}"
                    )
                for name in ("image_start", "image_end", "image_newline"):
                    self.assertEqual(params[name].dtype, torch.float32)
                    self.assertTrue(torch.equal(
                        params[name].data,
                        expected[name].to(torch.float32),
                    ))

    def test_loader_avoids_full_plain_dequant_for_vision(self) -> None:
        model = _active_model(0)
        _attach_dummy_method(model, self.file)
        with mock.patch.object(
            self.file, "plain", side_effect=AssertionError("full plain dequant called")
        ):
            _run_loader(model, self.config, self.file, self.parallel)

    def test_pp1_and_text_only_skip_all_vision_records_without_plain_reads(self) -> None:
        for label in ("pp1", "text-only"):
            with self.subTest(label=label):
                model = _no_tower_model()
                _attach_dummy_method(model, self.file)
                with mock.patch.object(
                    self.file, "plain", side_effect=AssertionError("vision record read")
                ):
                    _run_loader(model, self.config, self.file, self.parallel)
                self.assertEqual(model.loaded, [])
                self.assertEqual(list(model.vision.named_parameters()), [])
                self.assertEqual(
                    {name for name, _ in model.named_parameters()},
                    {"image_start", "image_end", "image_newline", "dummy.weight"},
                )
                self.assertTrue(model.image_start.is_meta)

    def test_non_deepseek_model_keeps_old_path(self) -> None:
        model = _active_model(0)
        _attach_dummy_method(model, self.file)
        config = _model_config(self.path)
        config.hf_config.model_type = "other_vision"
        seen = []

        def fake_load(weights):
            for name, _ in weights:
                seen.append(name)
            return {"layers.0.dummy.weight"}

        model.load_weights = fake_load
        # Existing path leaves vision records to the model loader.  The fake
        # loader records names without filling params, so the loader's leftover
        # check still fails; what matters here is that the old path saw them.
        with mock.patch.object(fitq_loader, "validate_vision_tp"), mock.patch.object(
            fitq_loader, "get_current_vllm_config",
            return_value=SimpleNamespace(
                quant_config=SimpleNamespace(may_unpack=lambda name: True, model_layer=int, edit=None),
                parallel_config=self.parallel,
            ),
        ), mock.patch.object(torch.cuda, "is_available", return_value=False):
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            with self.assertRaisesRegex(ValueError, "parameters were not in the file"):
                loader.load_weights(model, config)
        self.assertIn("vision.blocks.0.attn.wqkv.weight", seen)


if __name__ == "__main__":
    unittest.main()
