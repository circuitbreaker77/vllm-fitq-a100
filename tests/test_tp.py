# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for FITQ TP planning, direct shard reads and rotation-preserving math."""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq.fitqfile import CODES1, CODES2, SCALES, FitqFile  # noqa: E402
from vllm_fitq.tp import MatrixShard, balanced_bounds, plan_linear  # noqa: E402
from vllm_fitq.unpack import SPEC, decode_tiles, hadamard, signs, unpack  # noqa: E402


class FakeFile:
    """In-memory FitqFile surface; parts hold tensors rather than file offsets."""

    def __init__(self, tensors: dict, version: int = 1, block: int = 0):
        self.tensors, self.version, self.block = tensors, version, block

    def halves(self, name: str) -> tuple:
        return self.tensors[name].get("halves", (self.tensors[name],))

    def record_part(self, name: str, rec: dict, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        return rec["data"][part].reshape(shape)

    def part(self, name: str, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        halves = self.halves(name)
        if len(halves) > 1:
            if part == "streams":
                raise ValueError(f"{name}: two matrices, use streams()")
            return torch.cat([self.record_part(name, h, part, dtype, (shape[0] // 2, *shape[1:])) for h in halves])
        return self.record_part(name, halves[0], part, dtype, shape)

    def streams(self, name: str, device) -> torch.Tensor:
        rec = self.tensors[name]
        n, k = rec["shape"]
        words = (CODES1 if self.version == 1 else CODES2)[rec["code"]]
        if self.version == 1:
            return self.part(name, "streams", torch.int32, (n // 16, k // 16, words)).to(device)
        halves = self.halves(name)
        if len(halves) == 1:
            return self.part(name, "streams", torch.int32, (k // 16, n // 16, words)).to(device).transpose(0, 1)
        return torch.cat([self.record_part(name, h, "streams", torch.int32, (k // 16, n // 2 // 16, words)).to(device).transpose(0, 1)
                          for h in halves])

    def s_row(self, name: str) -> torch.Tensor:
        return self.part(name, "s_row", SCALES[self.version], (self.tensors[name]["shape"][0],))

    def on_card(self, name: str, part: str, dtype: torch.dtype, shape, device) -> torch.Tensor:
        return self.part(name, part, dtype, shape).to(device)

    def plain(self, name: str, device, dtype=None) -> torch.Tensor:
        rec = self.tensors[name]
        if rec["kind"] == "exact":
            return self.part(name, "data", rec["data"]["data"].dtype, rec["shape"]).to(device=device, dtype=dtype)
        return unpack(self, name, device, dtype or torch.bfloat16)

    def off_bits(self, name: str) -> torch.Tensor:
        mask = self.part(name, "mask", torch.uint8, (self.tensors[name]["shape"][0],))
        bits = (1 - mask.view(-1, 32).to(torch.int64)) << torch.arange(32, dtype=torch.int64)
        return bits.sum(1).to(torch.uint32).view(torch.int32)


def write_v1(path: Path, file: FakeFile) -> None:
    payload, tensors = bytearray(), {}
    for name, rec in file.tensors.items():
        meta = {k: v for k, v in rec.items() if k not in ("data", "halves")}
        meta["parts"] = {}
        for part, tensor in rec["data"].items():
            while len(payload) % 64:
                payload.append(0)
            raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
            meta["parts"][part] = [len(payload), len(raw)]
            payload += raw
        tensors[name] = meta
    header = {
        "format": "FITQ", "version": 1,
        "meta": {"signature": "0" * 64, "names": {
            "embedding": "embed.weight", "experts": "experts", "head": "head.weight", "layers": "layers.",
        }},
        "tensors": tensors,
    }
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 64)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sIQ", b"FITQ", 1, len(text)))
        fh.write(text)
        fh.write(payload)


def add_sign(file: FakeFile, name: str, width: int, seed: int) -> None:
    bits = torch.arange((width + 31) // 32, dtype=torch.int32) * 747796405 + seed
    file.tensors[name] = {
        "kind": "signs", "shape": [width], "parts": {"bits": (0, bits.numel() * 4)},
        "data": {"bits": bits},
    }


def add_matrix(file: FakeFile, name: str, n: int, k: int, *, kind: str = "plain8", code: str = "t3",
               rot_in: int = 64, rot_out: int = 32, sign_name: str | None = None,
               up_rot_out: int | None = None, seed: int = 0, masked: bool = False) -> dict:
    rec = {
        "kind": kind, "shape": [n, k], "rot_in": rot_in, "rot_out": rot_out,
        "parts": {}, "data": {},
    }
    if kind == "packed":
        rec.update(code=code, unit=0.03125)
        words = (CODES1 if file.version == 1 else CODES2)[code]
        shape = (n // 16, k // 16, words) if file.version == 1 else (k // 16, n // 16, words)
        data = torch.arange(math.prod(shape), dtype=torch.int32).reshape(shape) * 2654435761 + seed
        rec["parts"]["streams"] = (0, data.numel() * 4)
        rec["data"]["streams"] = data
    elif kind == "plain8":
        data = (torch.arange(n * k, dtype=torch.int32).reshape(n, k) * 37 + seed) % 256
        rec["parts"]["u8"] = (0, data.numel())
        rec["data"]["u8"] = data.to(torch.uint8)
    elif kind == "exact":
        rec["dtype"] = "BF16"
        data = torch.randn(n, k, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))
        rec["parts"]["data"] = (0, data.numel() * 2)
        rec["data"]["data"] = data
    else:
        raise ValueError(kind)
    if kind != "exact":
        scales = torch.linspace(0.01, 0.02, n, dtype=SCALES[file.version]) + seed / 1000
        rec["parts"]["s_row"] = (0, scales.numel() * scales.element_size())
        rec["data"]["s_row"] = scales
        sign_name = sign_name or f"{name}.input_signs"
        add_sign(file, sign_name, k, seed + 17)
        rec["sign_in"] = sign_name
        out = torch.arange((n + 31) // 32, dtype=torch.int32) * 2246822519 + seed
        rec["parts"]["out_signs"] = (0, out.numel() * 4)
        rec["data"]["out_signs"] = out
        if masked:
            mask = (torch.arange(n, dtype=torch.int64) % 3 != 0).to(torch.uint8)
            rec["parts"]["mask"] = (0, mask.numel())
            rec["data"]["mask"] = mask
    if up_rot_out is not None:
        rec["up_rot_out"] = up_rot_out
    file.tensors[name] = rec
    return rec


def add_split_gate_up(file: FakeFile, name: str, n: int, k: int, *, version: int = 1) -> None:
    gate = add_matrix(file, name + ".gate", n, k, kind="packed", code="fq2" if version == 2 else "t3",
                      rot_in=128, rot_out=64, sign_name=name + ".shared_signs", seed=3)
    up = add_matrix(file, name + ".up", n, k, kind="packed", code="fq2" if version == 2 else "t3",
                    rot_in=128, rot_out=128, sign_name=name + ".shared_signs", seed=5)
    file.tensors[name] = {
        **gate, "shape": [2 * n, k], "halves": (gate, up), "up_rot_out": 128,
        "parts": {p: (None, 2 * size) for p, (_, size) in gate["parts"].items()},
    }
    for half in (gate, up):
        file.tensors.pop(name + (".gate" if half is gate else ".up"))


def finish_original(shard: MatrixShard, x: torch.Tensor, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Apply local scales, output signs/rotations, masks and input signs/rotation."""
    x = x * values["s_row"].float()[:, None]
    at = 0
    for (start, stop), rot in zip(shard.rows, shard.row_rotations):
        width = stop - start
        part = x[at:at + width]
        if rot > 1:
            words = values["out_signs"][at // 32:(at + width) // 32]
            part = hadamard(part.T, rot).T * signs(words, width)[:, None]
        x[at:at + width] = part
        at += width
    if shard.rot_in > 1:
        x = hadamard(x, shard.rot_in) * signs(values["sign_in"], shard.k)[None, :]
    words = (shard.n + 31) // 32
    if values["out_signs"].numel() >= 2 * words:  # output_mask bits follow the sign words
        mask_words = values["out_signs"][words:2 * words]
        mask = ((mask_words[:, None].to(torch.int64) >> torch.arange(32)) & 1).reshape(-1)[:shard.n].bool()
        x[mask] = 0
    return x


def original_plain(shard: MatrixShard, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Decode a loaded plain8 shard without using the production TP packer."""
    n, k = shard.n, shard.k
    packed = values["weight_q"]
    raw = packed.view(n // 16, -1, 16, 64).transpose(1, 2).reshape(n, -1, 4, 4, 4)
    raw = raw.transpose(2, 3).reshape(n, -1)[:, :k]
    return finish_original(shard, raw.float() - 128, values)


def original_packed(shard: MatrixShard, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reverse the kernel tile layout and decode a packed shard numerically."""
    packed = values["weight_q"]
    raw = packed.transpose(2, 3).reshape(shard.n // 16, -1, packed.shape[2])[:, :shard.k // 16]
    q = decode_tiles(raw.flatten(0, 1), shard.rec["code"]).view(
        shard.n // 16, shard.k // 16, 16, 16)
    x = (q.transpose(1, 2).reshape(-1, shard.k) - SPEC[shard.rec["code"]][7] / 256)
    return finish_original(shard, x * float(shard.rec["unit"]), values)


def expected_shard(file: FakeFile, shard: MatrixShard) -> torch.Tensor:
    full = unpack(file, shard.name, "cpu", torch.float32)
    return torch.cat([full[a:b, shard.cols[0]:shard.cols[1]] for a, b in shard.rows])


class TestTPPlanningAndReads(unittest.TestCase):
    def test_balanced_bounds_cover_uneven_widths(self) -> None:
        self.assertEqual([balanced_bounds(384, r, 4, 64, "e") for r in range(4)],
                         [(0, 128), (128, 256), (256, 320), (320, 384)])
        self.assertEqual([balanced_bounds(640, r, 4, 128, "e") for r in range(4)],
                         [(0, 256), (256, 384), (384, 512), (512, 640)])
        for full, parts, align in ((128, 4, 64), (192, 2, 128)):
            with self.assertRaises(NotImplementedError):
                balanced_bounds(full, 0, parts, align, "expert")

    def test_fused_column_shards_tp2_and_tp4(self) -> None:
        file = FakeFile({})
        add_matrix(file, "qkv", 384, 128, rot_in=64, rot_out=32)
        for tp, rank in ((2, 1), (4, 2)):
            with self.subTest(tp=tp):
                local = 128 // tp
                mode, shards = plan_linear(file, ["qkv"], rank, tp, 128, [local] * 3, 128, 384)
                shard = shards[0]
                self.assertEqual(mode, "column")
                self.assertEqual((shard.n, shard.k), (3 * local, 128))
                self.assertEqual(len(shard.rows), 3)
                values = shard.load()
                torch.testing.assert_close(original_plain(shard, values), expected_shard(file, shard), rtol=1e-5, atol=1e-5)

    def test_row_shards_sum_to_full_product_tp2_and_tp4(self) -> None:
        file = FakeFile({})
        add_matrix(file, "down", 128, 256, rot_in=64, rot_out=32)
        full = unpack(file, "down", "cpu", torch.float32)
        x = torch.randn(3, 256, generator=torch.Generator().manual_seed(9))
        expected = x @ full.T
        for tp in (2, 4):
            partial = torch.zeros_like(expected)
            for rank in range(tp):
                width = 256 // tp
                mode, shards = plan_linear(file, ["down"], rank, tp, width, [128], 256, 128)
                shard = shards[0]
                self.assertEqual(mode, "row")
                self.assertEqual(shard.cols, (rank * width, (rank + 1) * width))
                local = original_plain(shard, shard.load())
                torch.testing.assert_close(local, expected_shard(file, shard), rtol=1e-5, atol=1e-5)
                partial += x[:, shard.cols[0]:shard.cols[1]] @ local.T
            torch.testing.assert_close(partial, expected, rtol=2e-5, atol=2e-5)

    def test_packed_v1_and_exact_reads(self) -> None:
        file = FakeFile({})
        add_matrix(file, "packed", 64, 128, kind="packed", rot_in=64, rot_out=32)
        add_matrix(file, "exact", 30, 20, kind="exact", rot_in=1, rot_out=1)
        packed = MatrixShard(file, "packed", [(32, 64)], (64, 128))
        values = packed.load()
        torch.testing.assert_close(original_packed(packed, values), expected_shard(file, packed),
                                   rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(values["s_row"], file.s_row("packed")[32:64])
        torch.testing.assert_close(values["sign_in"], file.part("packed.input_signs", "bits", torch.int32, (4,))[2:4])
        exact = MatrixShard(file, "exact", [(5, 25)], (4, 20))
        torch.testing.assert_close(exact.load()["weight_q"], file.plain("exact", "cpu")[5:25, 4:20])

    def test_v2_split_gate_up_read(self) -> None:
        file = FakeFile({}, version=2, block=128)
        add_split_gate_up(file, "expert", 256, 128, version=2)
        shard = MatrixShard(file, "expert", [(128, 256), (384, 512)], (0, 128), (64, 128))
        values = shard.load()
        torch.testing.assert_close(original_packed(shard, values), expected_shard(file, shard),
                                   rtol=1e-4, atol=1e-4)
        with self.assertRaises(NotImplementedError):
            MatrixShard(file, "expert", [(0, 128), (256, 384)], (0, 64), (64, 128))

    def test_real_v1_container_shard_read(self) -> None:
        fake = FakeFile({})
        add_matrix(fake, "m", 64, 128, rot_in=64, rot_out=32)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            write_v1(path, fake)
            file = FitqFile(str(path))
            shard = MatrixShard(file, "m", [(32, 64)], (64, 128))
            torch.testing.assert_close(original_plain(shard, shard.load()), expected_shard(file, shard),
                                       rtol=1e-5, atol=1e-5)

    def test_output_mask_shard_reads_bits_and_zeros(self) -> None:
        file = FakeFile({})
        add_matrix(file, "masked", 256, 128, rot_in=64, rot_out=32, masked=True)
        full_signs = file.tensors["masked"]["data"]["out_signs"]
        full_mask = file.off_bits("masked")
        for tp, rank in ((2, 1), (4, 3)):
            with self.subTest(tp=tp):
                local = 256 // tp
                mode, shards = plan_linear(file, ["masked"], rank, tp, 128, [local], 128, 256)
                self.assertEqual(mode, "column")
                shard = shards[0]
                values = shard.load()
                words = (shard.n + 31) // 32
                self.assertEqual(values["out_signs"].shape, (2 * words,))
                torch.testing.assert_close(
                    values["out_signs"][:words],
                    full_signs[rank * local // 32:(rank + 1) * local // 32],
                )
                torch.testing.assert_close(
                    values["out_signs"][words:],
                    full_mask[rank * local // 32:(rank + 1) * local // 32],
                )
                expected = expected_shard(file, shard)
                self.assertTrue((expected == 0).any())
                torch.testing.assert_close(original_plain(shard, values), expected, rtol=1e-5, atol=1e-5)

    def test_rotation_boundary_errors(self) -> None:
        file = FakeFile({})
        add_matrix(file, "m", 128, 256, rot_in=128, rot_out=64)
        with self.assertRaisesRegex(NotImplementedError, "output shard"):
            MatrixShard(file, "m", [(32, 64)], (0, 256))
        with self.assertRaisesRegex(NotImplementedError, "input shard"):
            MatrixShard(file, "m", [(0, 128)], (64, 128))


if __name__ == "__main__":
    unittest.main()
