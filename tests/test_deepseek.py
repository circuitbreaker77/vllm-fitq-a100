# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the DeepSeek-V4.1 FITQ loader/config integration."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq import loader as fitq_loader  # noqa: E402
from vllm_fitq.engram import decode_int8row_rows, row_cache_bytes  # noqa: E402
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


class TestDeepSeekConfigAndEngram(unittest.TestCase):
    def test_fitq_config_claims_explicit_fitq_only(self) -> None:
        from vllm_fitq.quant import FitqConfig

        self.assertEqual(FitqConfig.override_quantization_method({}, "fitq"), "fitq")
        self.assertIsNone(FitqConfig.override_quantization_method({}, "fp8"))
        self.assertIsNone(FitqConfig.override_quantization_method({}, None))

    def test_engram_on_disk_uses_direct_int8row_table(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            table = {"kind": "int8row", "layer": 1, "role": "table", "shape": [3, 4]}
            _write_container(path, {"layers.1.engram.embed.weight": (table, {"u8": bytes(12), "scale": bytes(6)})})
            file = FitqFile(str(path))
            layout = SimpleNamespace(
                head_dim=4, n_hash_cols=3, layer_ids=(1,), num_embeddings=(3,),
                primes=(((1, 1, 1),),),
            )
            cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
            )
            with mock.patch.object(deepseek41, "get_current_vllm_config", return_value=cfg), \
                 mock.patch.object(torch.cuda, "is_available", return_value=False):
                engram = deepseek41.EngramOnDisk(layout, 0, file=file)
            try:
                self.assertFalse(engram.cpu_offload)
                self.assertIsNone(engram._packed)
                self.assertIsNone(engram.collapse_huge_pages())
                self.assertEqual(engram.num_embeddings, 3)
                self.assertEqual(engram.dim, 4)
                self.assertEqual(engram.n_hash_cols, 3)
                self.assertEqual(engram.table.spec.name, "layers.1.engram.embed.weight")
                self.assertEqual(engram.table.spec.rows, 3)
                self.assertEqual(engram.table.spec.row_bytes, 4)
                self.assertIsNotNone(engram.table.raw_data)
            finally:
                engram.table.close()

    def test_engram_on_disk_ds_cache_default_and_prefetch_switch(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            table = {"kind": "int8row", "layer": 1, "role": "table", "shape": [4, 4]}
            _write_container(path, {"layers.1.engram.embed.weight": (table, {"u8": bytes(16), "scale": bytes(8)})})
            file = FitqFile(str(path))
            layout = SimpleNamespace(
                head_dim=4, n_hash_cols=3, layer_ids=(1,), num_embeddings=(4,),
                primes=(((1, 1, 1),),),
            )
            cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VLLM_ENGRAM_ROW_CACHE_GIB", None)
                os.environ.pop("VLLM_ENGRAM_PREFETCH", None)
                os.environ["VLLM_ENGRAM_PLACEMENT"] = "ssd"
                with mock.patch.object(deepseek41, "get_current_vllm_config", return_value=cfg), \
                     mock.patch.object(torch.cuda, "is_available", return_value=False):
                    engram = deepseek41.EngramOnDisk(layout, 0, file=file)
                try:
                    self.assertFalse(engram.cpu_offload)
                    # TP=1 local head range is 3 of the 4 rows here.
                    self.assertEqual(engram.table.spec.cache_bytes, row_cache_bytes(24.0) * 3 // 4)
                finally:
                    engram.table.close()
            with mock.patch.dict(os.environ, {
                "VLLM_ENGRAM_ROW_CACHE_GIB": "14",
                "VLLM_ENGRAM_PREFETCH": "1",
                "VLLM_ENGRAM_PLACEMENT": "ssd",
            }):
                with mock.patch.object(deepseek41, "get_current_vllm_config", return_value=cfg), \
                     mock.patch.object(torch.cuda, "is_available", return_value=False):
                    engram = deepseek41.EngramOnDisk(layout, 0, file=file)
                try:
                    self.assertTrue(engram.cpu_offload)
                    self.assertEqual(engram.table.spec.cache_bytes, row_cache_bytes(14.0) * 3 // 4)
                finally:
                    engram.table.close()

    def test_engram_on_disk_rejects_packedrow(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            table = {
                "kind": "packedrow", "code": "t3", "layer": 1, "role": "table", "shape": [3, 4]
            }
            _write_container(path, {"layers.1.engram.embed.weight": (table, {"streams": bytes(12), "scale": bytes(6)})})
            file = FitqFile(str(path))
            layout = SimpleNamespace(
                head_dim=4, n_hash_cols=3, layer_ids=(1,), num_embeddings=(3,),
                primes=(((1, 1, 1),),),
            )
            cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
            )
            with mock.patch.object(deepseek41, "get_current_vllm_config", return_value=cfg):
                with self.assertRaisesRegex(NotImplementedError, "packedrow"):
                    deepseek41.EngramOnDisk(layout, 0, file=file)

    def test_deepseek_config_class_switch_and_unpack_rules(self) -> None:
        from vllm_fitq.quant import FitqConfig

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _make_ds_synthetic(path)
            cfg = FitqConfig()
            cfg.file = FitqFile(str(path))

            class HF:
                model_type = "deepseek_v41"

                def get_text_config(self):
                    return self

            cfg.maybe_update_config(str(path), HF())
            self.assertEqual(type(cfg).__name__, "FitqDeepseekV41Config")
            self.assertTrue(cfg.may_unpack("layers.0.attn.wo_a.weight"))
            self.assertTrue(cfg.may_unpack("layers.0.attn.indexer.wk.weight"))


def _tp_layout():
    return SimpleNamespace(
        head_dim=4,
        n_hash_cols=3,
        layer_ids=(1,),
        num_embeddings=(10,),
        primes=(((2, 3, 5),),),
    )


def _tp_config(tp=2, dp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=dp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )


def _tp_file(path):
    table = {
        "kind": "int8row",
        "layer": 1,
        "role": "table",
        "shape": [10, 4],
    }
    scales = torch.arange(10, dtype=torch.float16).numpy().tobytes()
    _write_container(
        path,
        {"layers.1.engram.embed.weight": (table, {"u8": bytes(range(40)), "scale": scales})},
    )
    return FitqFile(str(path))


def _distributed(rank, gather=None):
    module = types.ModuleType("vllm.distributed")
    module.get_tensor_model_parallel_rank = lambda: rank
    if gather is not None:
        module.tensor_model_parallel_all_gather = gather
    return module


class _RecordingTable:
    def __init__(self):
        self.calls = []

    def lookup(self, indices, out, background=False):
        self.calls.append((indices.clone(), out.shape, background))
        out.copy_(
            indices.to(out.dtype)
            .unsqueeze(-1)
            .expand(indices.shape[0], indices.shape[1], out.shape[-1])
        )


class _RangeOps:
    """Fake row reader with the same local-ID abort contract as the C++ op."""

    def __init__(self, file, name, vocab_start, local_rows):
        self.full_data = file.part(name, "u8", torch.uint8, (10, 4))
        self.full_scales = file.part(name, "scale", torch.float16, (10,))
        self.vocab_start = vocab_start
        self.local_rows = local_rows
        self.ids = None

    def engram_create(self, fd, data_base, scale_base, row_bytes, total_rows, cache_bytes):
        assert total_rows == self.local_rows
        return 55

    def engram_lookup(self, handle, ids, host_ids, stage_data, stage_scales,
                      raw_data, raw_scales, ram_table, ram_scales):
        host_ids[:ids.numel()].copy_(ids)
        self.ids = host_ids[:ids.numel()].tolist()
        for i, row in enumerate(self.ids):
            if row < -1 or row >= self.local_rows:
                raise AssertionError(f"row reader abort for local ID {row}")
            if row < 0:
                raw_data[i].zero_()
                raw_scales[i] = 0
            else:
                raw_data[i].copy_(self.full_data[row + self.vocab_start])
                raw_scales[i] = self.full_scales[row + self.vocab_start]

    def engram_destroy(self, handle):
        return None


class TestEngramTP(unittest.TestCase):
    def _range_engram(self, file, deepseek41):
        with mock.patch.dict(
            sys.modules, {"vllm.distributed": _distributed(1)}
        ), mock.patch.object(
            deepseek41, "get_current_vllm_config", return_value=_tp_config()
        ), mock.patch.object(torch.cuda, "is_available", return_value=False):
            engram = deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)
        ops = _RangeOps(
            file,
            engram.table.spec.name,
            engram.vocab_start_idx,
            engram.table.spec.rows,
        )
        engram.table.ops_module = ops
        return engram, ops

    def test_global_dead_id_and_out_of_range_are_masked(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            file = _tp_file(Path(td) / "model.fitq")
            engram, ops = self._range_engram(file, deepseek41)
            indices = torch.tensor([
                [0, 0, 9],   # upper valid boundary -> local 4
                [0, 0, -1],  # global DEAD_ID -> local -1, not -6
                [0, 0, 10],  # above local range -> local -1
                [0, 0, 0],   # owned by another head -> local -1
                [0, 0, 5],   # lower valid boundary -> local 0
            ])
            out = torch.empty((5, 2, 4), dtype=torch.bfloat16)
            engram.lookup(indices, out)
            self.assertEqual(ops.ids, [4, -1, -1, -1, -1, -1, -1, -1, 0, -1])
            full_data = file.part(engram.table.spec.name, "u8", torch.uint8, (10, 4))
            full_scales = file.part(engram.table.spec.name, "scale", torch.float16, (10,))
            for row, source in ((0, 9), (4, 5)):
                expected = decode_int8row_rows(
                    full_data[source:source + 1],
                    full_scales[source:source + 1],
                    out_dtype=torch.bfloat16,
                )
                self.assertTrue(torch.equal(out[row, 0], expected[0]))
            self.assertFalse(out[0, 1].any())
            self.assertFalse(out[1:4].any())
            self.assertFalse(out[4, 1].any())
            engram.table.close()

    def test_all_dummy_profile_rows_are_zero_without_abort(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            file = _tp_file(Path(td) / "model.fitq")
            engram, ops = self._range_engram(file, deepseek41)
            out = torch.empty((3, 2, 4), dtype=torch.bfloat16)
            engram.lookup(torch.full((3, 3), -1, dtype=torch.int64), out)
            self.assertEqual(ops.ids, [-1] * 6)
            self.assertFalse(out.any())
            engram.table.close()

    def test_tp2_head_ranges_and_local_only_lookup(self) -> None:
        from vllm_fitq import deepseek41

        for rank, head_start, vocab_start, expected_ids in (
            (0, 0, 0, [[1, 4]]),
            (1, 2, 5, [[4, -1]]),
        ):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as td:
                file = _tp_file(Path(td) / "model.fitq")

                def fail_gather(*args, **kwargs):
                    raise AssertionError("lookup must not gather")

                with mock.patch.dict(
                    sys.modules, {"vllm.distributed": _distributed(rank, fail_gather)}
                ), mock.patch.object(
                    deepseek41, "get_current_vllm_config", return_value=_tp_config()
                ), mock.patch.object(torch.cuda, "is_available", return_value=False):
                    engram = deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)
                    self.assertEqual(engram.part_n_hash_cols, 2)
                    self.assertEqual(engram.head_start, head_start)
                    self.assertEqual(engram.vocab_start_idx, vocab_start)
                    self.assertEqual(engram.vocab_end_idx, vocab_start + 5)
                    self.assertEqual(engram.part_num_embeddings, 5)
                    self.assertEqual(engram.table.spec.row_start, vocab_start)
                    self.assertEqual(engram.table.spec.rows, 5)
                    self.assertEqual(engram.table.spec.full_rows, 10)
                    self.assertEqual(engram.table.max_rows, 16)
                    engram.table.close()
                    recording = _RecordingTable()
                    engram.table = recording
                    out = torch.empty((1, 2, 4), dtype=torch.bfloat16)
                    engram.lookup(torch.tensor([[1, 4, 9]]), out, background=True)
                self.assertEqual(recording.calls[0][0].tolist(), expected_ids)
                self.assertEqual(recording.calls[0][1], (1, 2, 4))
                self.assertTrue(recording.calls[0][2])

    def test_forward_gathers_after_local_lookup(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            file = _tp_file(Path(td) / "model.fitq")
            full = torch.arange(12, dtype=torch.bfloat16).reshape(1, 3, 4)
            seen = {}

            def gather(out, dim):
                seen["shape"] = out.shape
                seen["dim"] = dim
                return full

            with mock.patch.dict(
                sys.modules, {"vllm.distributed": _distributed(1, gather)}
            ), mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config()
            ), mock.patch.object(torch.cuda, "is_available", return_value=False):
                engram = deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)
                engram.table.close()
                recording = _RecordingTable()
                engram.table = recording
                result = engram.forward(torch.tensor([[1, 4, 9]]))
            self.assertEqual(seen, {"shape": (1, 2, 4), "dim": 1})
            self.assertTrue(torch.equal(result, full))
            self.assertEqual(recording.calls[0][0].tolist(), [[4, -1]])

    def test_q6k_fallback_is_rejected_under_tp(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _write_container(path, {})
            file = FitqFile(str(path))
            with mock.patch.dict(
                sys.modules, {"vllm.distributed": _distributed(0)}
            ), mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config()
            ), mock.patch.dict(os.environ, {"FITQ_ENGRAM_TABLE": "unused.gguf"}):
                with self.assertRaisesRegex(NotImplementedError, "Q6_K.*tensor parallelism"):
                    deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)

    def test_q6k_fallback_preserves_tp1(self) -> None:
        from vllm_fitq import deepseek41

        class FakeQ6K:
            def __init__(self, path, offset, rows, most):
                self.args = (path, offset, rows, most)
                self.total = 10
                self.called = False

            def lookup(self, indices, out):
                self.called = True

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _write_container(path, {})
            file = FitqFile(str(path))
            with mock.patch.object(deepseek41, "Q6KTable", FakeQ6K), mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config(tp=1)
            ), mock.patch.dict(os.environ, {"FITQ_ENGRAM_TABLE": "unused.gguf"}):
                engram = deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)
                self.assertEqual(engram.table.args, ("unused.gguf", 0, 10, 24))
                engram.lookup(torch.zeros((1, 3), dtype=torch.int32), torch.empty((1, 3, 4)))
                self.assertTrue(engram.table.called)

    def test_dp_and_empty_head_shards_are_rejected(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            file = _tp_file(Path(td) / "model.fitq")
            with mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config(tp=1, dp=2)
            ):
                with self.assertRaisesRegex(NotImplementedError, "data parallelism"):
                    deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)
            with mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config(tp=4)
            ):
                with self.assertRaisesRegex(NotImplementedError, "without hash heads"):
                    deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)


if __name__ == "__main__":
    unittest.main()
