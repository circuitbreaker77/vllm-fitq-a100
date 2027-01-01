# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU unit tests for direct int8row Engram tables and row-cache placement."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq.engram import (  # noqa: E402
    COUNTER_LOG_ENV,
    COUNTER_LOG_INTERVAL_ENV,
    DS_DEFAULT_ROW_CACHE_GIB,
    PREFETCH_ENV,
    STATS_FIELDS,
    EngramTableSpec,
    FitqInt8RowTable,
    decode_int8row_rows,
    normalize_engram_placement,
    parse_row_cache_gib,
    resolve_engram_placement,
    resolve_engram_prefetch,
    row_cache_bytes,
    row_cache_slots,
)
from vllm_fitq.fitqfile import FitqFile  # noqa: E402


def _write_container(path: Path, records: dict[str, tuple[dict, dict[str, bytes]]]) -> None:
    """Write a tiny FITQ 1.0 container; records maps name -> (metadata, parts bytes)."""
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


def _engram_records(rows: int = 4, dim: int = 8) -> tuple[dict, bytes, bytes]:
    data = bytes([(128 + i - 2 * rows) & 0xFF for i in range(rows * dim)])
    scales = torch.tensor([0.25 * (i + 1) for i in range(rows)], dtype=torch.float16)
    scale_bytes = scales.numpy().tobytes()
    record = {
        "kind": "int8row",
        "layer": 1,
        "role": "table",
        "shape": [rows, dim],
    }
    return record, data, scale_bytes


class TestEngramPlacementAndFormula(unittest.TestCase):
    def test_placement_resolution(self) -> None:
        self.assertEqual(normalize_engram_placement(None), "auto")
        self.assertEqual(normalize_engram_placement("SSD"), "ssd")
        self.assertEqual(resolve_engram_placement("ssd", table_bytes=100), "ssd")
        self.assertEqual(resolve_engram_placement("ram", table_bytes=100), "ram")
        self.assertEqual(
            resolve_engram_placement(
                "auto", table_bytes=100, scale_bytes=20, available_memory_bytes=119
            ),
            "ssd",
        )
        self.assertEqual(
            resolve_engram_placement(
                "auto", table_bytes=100, scale_bytes=20, available_memory_bytes=120
            ),
            "ram",
        )
        with self.assertRaises(ValueError):
            normalize_engram_placement("disk")

    def test_row_cache_math(self) -> None:
        self.assertEqual(parse_row_cache_gib(None), 14.0)
        self.assertEqual(parse_row_cache_gib("0"), 0.0)
        self.assertEqual(parse_row_cache_gib(0.5), 0.5)
        with self.assertRaises(ValueError):
            parse_row_cache_gib("-1")
        with self.assertRaises(ValueError):
            parse_row_cache_gib("nan")
        self.assertEqual(row_cache_bytes(2), 2 * (1 << 30))
        self.assertEqual(row_cache_slots(1024, 254), 4)  # entry = 256 bytes
        self.assertEqual(row_cache_slots(255, 254), 0)
        self.assertEqual(row_cache_slots(0, 254), 0)

    def test_row_cache_defaults_and_prefetch_resolution(self) -> None:
        # Generic default stays 14; DeepSeek's default is the 24 GiB/layer
        # Mooncake-safe proposal, and an explicit env value always wins.
        self.assertEqual(parse_row_cache_gib(None), 14.0)
        self.assertEqual(parse_row_cache_gib("", default=DS_DEFAULT_ROW_CACHE_GIB), 24.0)
        self.assertEqual(parse_row_cache_gib("14", default=DS_DEFAULT_ROW_CACHE_GIB), 14.0)
        self.assertEqual(DS_DEFAULT_ROW_CACHE_GIB, 24.0)
        with mock.patch.dict(os.environ, {PREFETCH_ENV: "1"}):
            self.assertTrue(resolve_engram_prefetch(cuda_available=False))
        with mock.patch.dict(os.environ, {PREFETCH_ENV: "0"}):
            self.assertFalse(resolve_engram_prefetch(cuda_available=True))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(PREFETCH_ENV, None)
            self.assertTrue(resolve_engram_prefetch(cuda_available=True))
            self.assertFalse(resolve_engram_prefetch(cuda_available=False))
            self.assertTrue(resolve_engram_prefetch(True, cuda_available=False))
        with mock.patch.dict(os.environ, {PREFETCH_ENV: "maybe"}):
            with self.assertRaisesRegex(ValueError, "VLLM_ENGRAM_PREFETCH"):
                resolve_engram_prefetch()

    def test_decode_formula(self) -> None:
        data = torch.tensor([[128, 129, 127, 0, 255]], dtype=torch.uint8)
        scales = torch.tensor([0.5], dtype=torch.float16)
        out = decode_int8row_rows(data, scales, out_dtype=torch.float32)
        expected = torch.tensor([[(128 - 128) * 0.5, (129 - 128) * 0.5,
                                  (127 - 128) * 0.5, (0 - 128) * 0.5,
                                  (255 - 128) * 0.5]], dtype=torch.float32)
        self.assertTrue(torch.equal(out, expected))
        bf16 = decode_int8row_rows(data, scales, out_dtype=torch.bfloat16)
        self.assertEqual(bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(bf16.float(), expected.to(torch.bfloat16).float()))
        with self.assertRaises(ValueError):
            decode_int8row_rows(data, torch.ones(2, dtype=torch.float16))


class TestEngramTable(unittest.TestCase):
    def test_spec_from_container_and_cache_selection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records()
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            spec = EngramTableSpec.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.25
            )
            self.assertEqual((spec.rows, spec.row_bytes), (4, 8))
            self.assertEqual(spec.placement, "ssd")
            self.assertEqual(spec.cache_bytes, row_cache_bytes(0.25))
            self.assertEqual(spec.table_bytes, 32)
            self.assertEqual(spec.scale_bytes, 8)
            self.assertTrue(spec.path.endswith("model.fitq"))
            self.assertGreater(spec.data_offset, 0)
            # The data offset points at the stored uint8 payload.
            with open(spec.path, "rb") as fh:
                fh.seek(spec.data_offset)
                self.assertEqual(fh.read(4), data[:4])
                fh.seek(spec.scale_offset)
                self.assertEqual(fh.read(4), scale_bytes[:4])
            ram_spec = EngramTableSpec.from_model_file(
                f, name, placement="auto", available_memory_bytes=1024
            )
            self.assertEqual(ram_spec.placement, "ram")
            self.assertEqual(ram_spec.cache_bytes, 0)
            ssd_spec = EngramTableSpec.from_model_file(
                f, name, placement="auto", available_memory_bytes=8
            )
            self.assertEqual(ssd_spec.placement, "ssd")

    def test_row_range_offsets_and_cache_share(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            full_data_offset = f.where(name, "u8")[1]
            full_scale_offset = f.where(name, "scale")[1]
            spec = EngramTableSpec.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.5, row_range=(2, 5)
            )
            self.assertEqual((spec.rows, spec.row_start, spec.full_rows, spec.total_rows), (3, 2, 8, 8))
            self.assertEqual(spec.data_offset, full_data_offset + 2 * 4)
            self.assertEqual(spec.scale_offset, full_scale_offset + 2 * 2)
            self.assertEqual(spec.cache_bytes, row_cache_bytes(0.5) * 3 // 8)
            self.assertEqual((spec.table_bytes, spec.full_table_bytes), (12, 32))
            self.assertEqual((spec.scale_bytes, spec.full_scale_bytes), (6, 16))
            with open(spec.path, "rb") as fh:
                fh.seek(spec.data_offset)
                self.assertEqual(fh.read(4), data[8:12])
                fh.seek(spec.scale_offset)
                self.assertEqual(fh.read(4), scale_bytes[4:8])

    def test_row_range_auto_uses_full_table_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            # The local rows need 18 bytes, but the aggregate table needs 48.
            ssd = EngramTableSpec.from_model_file(
                f, name, placement="auto", available_memory_bytes=20, row_range=(2, 5)
            )
            self.assertEqual(ssd.placement, "ssd")
            ram = EngramTableSpec.from_model_file(
                f, name, placement="auto", available_memory_bytes=48, row_range=(2, 5)
            )
            self.assertEqual(ram.placement, "ram")

    def test_row_range_ram_reads_local_rows(self) -> None:
        class Ops:
            def __init__(self):
                self.created = None

            def engram_create(self, *args):
                self.created = args
                return 7

            def engram_destroy(self, handle):
                return None

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            ops = Ops()
            table = FitqInt8RowTable.from_model_file(
                f, name, placement="ram", row_range=(2, 5), ops_module=ops, pin_memory=False
            )
            table.open()
            self.assertEqual(ops.created, (-1, 0, 0, 4, 3, 0))
            full_data = f.part(name, "u8", torch.uint8, (8, 4))
            full_scales = f.part(name, "scale", torch.float16, (8,))
            self.assertTrue(torch.equal(table._ram_table, full_data[2:5]))
            self.assertTrue(torch.equal(table._ram_scales, full_scales[2:5]))
            table.close()

    def test_row_range_rejects_invalid_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            for row_range in ((-1, 2), (5, 2), (0, 9), (2, 2)):
                with self.subTest(row_range=row_range), self.assertRaisesRegex(ValueError, "row range"):
                    EngramTableSpec.from_model_file(f, name, row_range=row_range)

    def test_cache_budget_is_aggregate_across_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            budget = row_cache_bytes(0.5)
            uneven = [
                EngramTableSpec.from_model_file(
                    f, name, placement="ssd", row_cache_gib=0.5, row_range=row_range
                )
                for row_range in ((0, 3), (3, 8))
            ]
            self.assertEqual([spec.cache_bytes for spec in uneven], [budget * 3 // 8, budget * 5 // 8])
            self.assertLessEqual(sum(spec.cache_bytes for spec in uneven), budget)
            equal = [
                EngramTableSpec.from_model_file(
                    f, name, placement="ssd", row_cache_gib=0.5, row_range=row_range
                )
                for row_range in ((0, 4), (4, 8))
            ]
            self.assertEqual(sum(spec.cache_bytes for spec in equal), budget)

    def test_default_row_cache_gib_is_model_specific(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VLLM_ENGRAM_ROW_CACHE_GIB", None)
                generic = EngramTableSpec.from_model_file(f, name, placement="ssd", row_range=(2, 6))
                ds = EngramTableSpec.from_model_file(
                    f, name, placement="ssd",
                    default_row_cache_gib=DS_DEFAULT_ROW_CACHE_GIB,
                    row_range=(2, 6),
                )
            self.assertEqual(generic.cache_bytes, row_cache_bytes(14.0) * 4 // 8)
            self.assertEqual(ds.cache_bytes, row_cache_bytes(24.0) * 4 // 8)
            with mock.patch.dict(os.environ, {"VLLM_ENGRAM_ROW_CACHE_GIB": "14"}):
                explicit = EngramTableSpec.from_model_file(
                    f, name, placement="ssd",
                    default_row_cache_gib=DS_DEFAULT_ROW_CACHE_GIB,
                    row_range=(2, 6),
                )
            self.assertEqual(explicit.cache_bytes, row_cache_bytes(14.0) * 4 // 8)

    def test_stats_and_counter_logging_contract(self) -> None:
        class StatsOps:
            def __init__(self):
                self.hits, self.misses, self.reads, self.slots = 0, 0, 0, 0
                self.calls = 0

            def engram_create(self, *args):
                return 9

            def engram_destroy(self, handle):
                return None

            def engram_lookup(self, handle, ids, host_ids, stage_data, stage_scales,
                              raw_data, raw_scales, ram_table, ram_scales):
                self.calls += 1
                n = ids.numel()
                self.hits += 2
                self.misses += n - 2
                self.reads += n - 2
                self.slots = 64
                for i, row in enumerate(ids.tolist()):
                    raw_data[i].fill_(int(row) & 0xFF if row >= 0 else 0)
                    raw_scales[i] = 1.0

            def engram_counters(self, handle):
                return torch.tensor([self.hits, self.misses, self.reads, self.slots], dtype=torch.int64)

            def engram_stats(self, handle):
                values = [self.hits, self.misses, self.reads, self.slots,
                          self.hits + self.misses, 2, 1, 4, 10, 0, 20, self.calls,
                          8, 8, 1, 8]
                assert len(values) == len(STATS_FIELDS)
                return torch.tensor(values, dtype=torch.int64)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=4, dim=8)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            log_path = Path(td) / "counters.jsonl"
            ops = StatsOps()
            with mock.patch.dict(os.environ, {
                COUNTER_LOG_ENV: str(log_path),
                COUNTER_LOG_INTERVAL_ENV: "0",
            }):
                table = FitqInt8RowTable.from_model_file(
                    f, name, placement="ssd", row_cache_gib=0.25,
                    ops_module=ops, pin_memory=False,
                )
            table.open()
            table.prepare(6, "cpu")
            out = torch.empty((2, 3, 8), dtype=torch.bfloat16)
            table.lookup(torch.tensor([[1, 0, 2], [3, 1, -1]], dtype=torch.int64), out)
            self.assertEqual(table.counters().tolist(), [2, 4, 4, 64])
            stats = table.stats()
            self.assertEqual(set(stats), set(STATS_FIELDS))
            self.assertEqual(stats["hits"], 2)
            self.assertEqual(stats["fetch_threads"], 8)
            # JSONL log line is written with counters, timing and layer name.
            table.lookup(torch.tensor([[1, 2, 3], [0, 0, 0]], dtype=torch.int64), out)
            lines = log_path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertEqual(first["table"], name)
            self.assertEqual(first["rows"], 6)
            self.assertEqual(first["hits"], 2)
            self.assertEqual(first["misses"], 4)
            self.assertEqual(first["reads"], 4)
            self.assertEqual(first["slots"], 64)
            self.assertEqual(first["delta"]["hits"], 2)
            self.assertEqual(first["delta"]["misses"], 4)
            self.assertIn("lookup_ms", first)
            self.assertGreaterEqual(first["lookup_ms"], 0.0)
            second = json.loads(lines[1])
            self.assertEqual(second["hits"], 4)
            self.assertEqual(second["misses"], 8)
            self.assertEqual(second["delta"]["hits"], 2)
            self.assertEqual(second["delta"]["misses"], 4)
            table.close()

            # Without engram_stats, stats() falls back to the four counters.
            class CounterOnlyOps:
                def engram_create(self, *args):
                    return 3

                def engram_destroy(self, handle):
                    return None

                def engram_counters(self, handle):
                    return torch.tensor([11, 7, 6, 5], dtype=torch.int64)

            table2 = FitqInt8RowTable.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.25,
                ops_module=CounterOnlyOps(), pin_memory=False,
            )
            table2.open()
            self.assertEqual(table2.stats(), {"hits": 11, "misses": 7, "reads": 6, "slots": 5})
            table2.close()

    def test_row_range_ssd_lookup_uses_local_ids(self) -> None:
        class Ops:
            def __init__(self, full_data, full_scales):
                self.full_data = full_data
                self.full_scales = full_scales
                self.created = None
                self.ids = None

            def engram_create(self, fd, data_base, scale_base, row_bytes, total_rows, cache_bytes):
                self.created = (data_base, scale_base, row_bytes, total_rows, cache_bytes)
                return 55

            def engram_lookup(self, handle, ids, host_ids, stage_data, stage_scales,
                              raw_data, raw_scales, ram_table, ram_scales):
                self.ids = ids.tolist()
                for i, row in enumerate(ids.tolist()):
                    if row < 0:
                        raw_data[i].zero_()
                        raw_scales[i] = 0
                    else:
                        raw_data[i].copy_(self.full_data[row + 2])
                        raw_scales[i] = self.full_scales[row + 2]

            def engram_destroy(self, handle):
                return None

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records(rows=8, dim=4)
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"
            full_data = f.part(name, "u8", torch.uint8, (8, 4))
            full_scales = f.part(name, "scale", torch.float16, (8,))
            ops = Ops(full_data, full_scales)
            table = FitqInt8RowTable.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.5,
                row_range=(2, 5), ops_module=ops, pin_memory=False,
            )
            table.open()
            self.assertEqual(
                ops.created,
                (table.spec.data_offset, table.spec.scale_offset, 4, 3, table.spec.cache_bytes),
            )
            table.prepare(6, "cpu")
            out = torch.empty((2, 3, 4), dtype=torch.bfloat16)
            table.lookup(torch.tensor([[0, 2, 1], [-1, 0, 2]], dtype=torch.int32), out)
            self.assertEqual(ops.ids, [0, 2, 1, -1, 0, 2])
            for row, col, source_row in ((0, 0, 2), (0, 1, 4), (0, 2, 3), (1, 1, 2), (1, 2, 4)):
                expected = decode_int8row_rows(
                    full_data[source_row:source_row + 1],
                    full_scales[source_row:source_row + 1],
                    out_dtype=torch.bfloat16,
                )
                self.assertTrue(torch.equal(out[row, col], expected[0]))
            self.assertFalse(out[1, 0].any())
            table.close()

    def test_rejects_packedrow_and_wrong_kind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records()
            packed = {**rec, "kind": "packedrow", "code": "t3"}
            _write_container(path, {"layers.1.engram.embed.weight": (packed, {"streams": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            with self.assertRaisesRegex(NotImplementedError, "packedrow"):
                EngramTableSpec.from_model_file(f, "layers.1.engram.embed.weight")

    def test_fake_ops_lifecycle_ssd_and_ram(self) -> None:
        class FakeOps:
            def __init__(self, rows: int):
                self.rows = rows
                self.created = None
                self.lookups = []
                self.destroyed = []
                self.calls = []

            def engram_create(self, fd, data_base, scale_base, row_bytes, total_rows, cache_bytes):
                self.created = (fd, data_base, scale_base, row_bytes, total_rows, cache_bytes)
                return 55

            def engram_lookup(self, handle, ids, host_ids, stage_data, stage_scales,
                              raw_data, raw_scales, ram_table, ram_scales):
                self.calls.append((handle, ids, host_ids, stage_data, stage_scales,
                                   raw_data, raw_scales, ram_table, ram_scales))
                n = ids.numel()
                self.lookups.append((handle, ids.tolist(), ram_table.numel() > 0))
                # Fill from the synthetic rows.
                for i, row in enumerate(ids.tolist()):
                    raw_data[i].fill_(0)
                    raw_data[i, :] = torch.tensor([(128 + row - 2 * self.rows + j) & 0xFF
                                                   for j in range(raw_data.shape[1])], dtype=torch.uint8)
                    raw_scales[i] = torch.tensor(0.25 * (row + 1), dtype=torch.float16)

            def engram_counters(self, handle):
                return torch.tensor([7, 3, 2, 5], dtype=torch.int64)

            def engram_destroy(self, handle):
                self.destroyed.append(handle)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records()
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            name = "layers.1.engram.embed.weight"

            # SSD placement: opens the file, passes offsets and cache size, and reuses fixed buffers.
            ops = FakeOps(4)
            table = FitqInt8RowTable.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.25,
                ops_module=ops, pin_memory=False,
            )
            table.open()
            self.assertEqual(ops.created[0] >= 0, True)  # real file descriptor
            self.assertEqual(ops.created[1:], (table.spec.data_offset, table.spec.scale_offset,
                                               8, 4, table.spec.cache_bytes))
            table.prepare(6, "cpu")
            out = torch.empty((2, 3, 8), dtype=torch.bfloat16)
            ids = torch.tensor([[1, 0, 2], [3, 1, 0]], dtype=torch.int64)
            table.lookup(ids, out)
            table.lookup(ids[:1], out[:1])
            self.assertEqual(ops.lookups, [(55, [1, 0, 2, 3, 1, 0], False),
                                           (55, [1, 0, 2], False)])
            # Same fixed staging/device tensors are forwarded on every call.
            self.assertIs(ops.calls[0][3], table.stage_data)
            self.assertIs(ops.calls[0][5], table.raw_data)
            self.assertIs(ops.calls[1][3], table.stage_data)
            self.assertIs(ops.calls[1][5], table.raw_data)
            self.assertEqual(table.counters().tolist(), [7, 3, 2, 5])
            expected = decode_int8row_rows(
                torch.tensor([[(128 + 1 - 8 + j) & 0xFF for j in range(8)],
                              [(128 + 0 - 8 + j) & 0xFF for j in range(8)],
                              [(128 + 2 - 8 + j) & 0xFF for j in range(8)]], dtype=torch.uint8),
                torch.tensor([0.5, 0.25, 0.75], dtype=torch.float16),
                out_dtype=torch.bfloat16,
            )
            self.assertTrue(torch.equal(out[0], expected))
            table.close()
            self.assertEqual(ops.destroyed, [55])
            self.assertIsNone(table.handle)

            # RAM placement: loads the full table into host tensors and passes fd=-1.
            ops2 = FakeOps(4)
            table2 = FitqInt8RowTable.from_model_file(
                f, name, placement="ram", ops_module=ops2, pin_memory=False
            )
            table2.open()
            self.assertEqual(ops2.created, (-1, 0, 0, 8, 4, 0))
            table2.prepare(2, "cpu")
            out2 = torch.empty((2, 8), dtype=torch.float32)
            table2.lookup(torch.tensor([0, 3], dtype=torch.int32), out2)
            self.assertEqual(ops2.lookups, [(55, [0, 3], True)])
            self.assertEqual(ops2.calls[0][7].shape, (4, 8))
            self.assertEqual(ops2.calls[0][8].shape, (4,))
            table2.close()

    def test_lookup_validates_capacity_and_output(self) -> None:
        class Ops:
            def engram_create(self, *args):
                return 1
            def engram_destroy(self, handle):
                return None

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            rec, data, scale_bytes = _engram_records()
            _write_container(path, {"layers.1.engram.embed.weight": (rec, {"u8": data, "scale": scale_bytes})})
            f = FitqFile(str(path))
            table = FitqInt8RowTable.from_model_file(
                f, "layers.1.engram.embed.weight", placement="ssd", ops_module=Ops(), pin_memory=False
            )
            table.prepare(2, "cpu")
            with self.assertRaisesRegex(ValueError, "exceeds staging capacity"):
                table.lookup(torch.zeros(3, dtype=torch.int32), torch.empty(3, 8, dtype=torch.bfloat16))
            with self.assertRaisesRegex(ValueError, "output has"):
                table.lookup(torch.zeros(1, dtype=torch.int32), torch.empty(1, 7, dtype=torch.bfloat16))
            table.close()


class TestRealHeader(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FITQ_TEST_MODEL_DIR"), "set FITQ_TEST_MODEL_DIR to a model.fitq folder")
    def test_real_model_engram_tables_resolve(self) -> None:
        f = FitqFile(os.environ["FITQ_TEST_MODEL_DIR"])
        names = [n for n, r in f.tensors.items() if ".engram." in n and r.get("role") == "table"]
        self.assertTrue(names)
        for name in names:
            spec = EngramTableSpec.from_model_file(f, name, placement="ssd", row_cache_gib=1)
            self.assertEqual(spec.placement, "ssd")
            self.assertGreater(spec.rows, 0)
            self.assertEqual(spec.row_bytes, spec.table_bytes // spec.rows)
            self.assertGreaterEqual(spec.data_offset, 0)
            self.assertGreaterEqual(spec.scale_offset, 0)


if __name__ == "__main__":
    unittest.main()
