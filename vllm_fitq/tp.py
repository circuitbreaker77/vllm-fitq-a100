# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Tensor-parallel shard plans and direct FITQ matrix reads.

A shard is valid only when every rotation block stays on one rank. The
loader reads just the local tiles, scales and sign words from the file; it
never materialises the full matrix on the compute device.
"""
from __future__ import annotations

import math
from itertools import accumulate

import torch
from torch import nn

from .fitqfile import CODES, DTYPES, SCALES, FitqFile

Row = tuple[int, int]
MATRIX_KINDS = ("packed", "plain8")


def align_up(value: int, align: int) -> int:
    return -(-value // align) * align


def quads(w: torch.Tensor) -> torch.Tensor:
    """File layout -> kernel layout: four neighbouring tiles interleaved word by word, inputs padded to 64."""
    if w.dtype == torch.uint8:
        n, k = w.shape
        pad = -k % 64  # stored bytes are weight + 128; padded inputs are always 0, so any byte works
        w = nn.functional.pad(w, (0, pad)).view(n, -1, 4, 4, 4).transpose(2, 3).reshape(n // 16, 16, -1, 64)
        return w.transpose(1, 2).reshape(n, -1)
    n, tiles, words = w.shape
    return nn.functional.pad(w, (0, 0, 0, -tiles % 4)).view(n, -1, 4, words).transpose(2, 3).contiguous()


def balanced_bounds(full: int, rank: int, parts: int, align: int, what: str) -> Row:
    """Cover `full` with contiguous, balanced `align`-sized chunks."""
    if align <= 0 or parts <= 0 or not 0 <= rank < parts:
        raise ValueError(f"{what}: invalid TP rank {rank}/{parts} or alignment {align}")
    if full <= 0 or full % align:
        raise NotImplementedError(f"{what}: width {full} is not a multiple of the required TP alignment {align}")
    tiles = full // align
    base, extra = divmod(tiles, parts)
    if base < 1:
        raise NotImplementedError(f"{what}: width {full} is too small for TP={parts} at alignment {align}")
    first = rank * base + min(rank, extra)
    return first * align, (first + base + (rank < extra)) * align


def _rotation(value: int, what: str, maximum: int) -> int:
    if value < 1 or value > maximum or value & (value - 1):
        raise NotImplementedError(f"{what}: rotation {value} is not a supported power of two up to {maximum}")
    return value


class MatrixShard:
    """One local matrix, addressed by row segments and one column interval in the stored record."""

    def __init__(self, file: FitqFile, name: str, rows: list[Row] | tuple[Row, ...], cols: Row,
                 row_rotations: list[int] | tuple[int, ...] | None = None):
        self.file, self.name = file, name
        self.rec = file.tensors[name]
        self.kind = self.rec["kind"]
        if self.kind not in (*MATRIX_KINDS, "exact"):
            raise NotImplementedError(f"{name}: TP does not support kind {self.kind}")
        self.full_n, self.full_k = self.rec["shape"]
        self.rows, self.cols = tuple(rows), tuple(cols)
        if not self.rows or any(not 0 <= a < b <= self.full_n for a, b in self.rows):
            raise ValueError(f"{name}: invalid local row segments {self.rows} for {self.full_n} rows")
        if any(a >= b for (_, a), (b, _) in zip(self.rows, self.rows[1:])):
            raise ValueError(f"{name}: row segments overlap or are out of order: {self.rows}")
        if not 0 <= self.cols[0] < self.cols[1] <= self.full_k:
            raise ValueError(f"{name}: invalid local columns {self.cols} for {self.full_k} inputs")
        self.n = sum(b - a for a, b in self.rows)
        self.k = self.cols[1] - self.cols[0]
        self.rot_in = _rotation(self.rec.get("rot_in", 1), name, 32768)
        rotations = (self.rec.get("rot_out", 1),) * len(self.rows) if row_rotations is None else row_rotations
        if len(rotations) != len(self.rows):
            raise ValueError(f"{name}: one output rotation is needed per row segment")
        self.row_rotations = tuple(_rotation(r, name, 128) for r in rotations)
        self.halves = file.halves(name)
        sign_halves = ["out_signs" in h["parts"] for h in self.halves]
        if any(sign_halves) and not all(sign_halves):
            raise NotImplementedError(f"{name}: separate gate/up halves differ in output signs")
        self.has_out_signs = bool(sign_halves and sign_halves[0])
        masked_halves = ["mask" in h["parts"] for h in self.halves]
        if len(self.halves) > 1 and any(masked_halves):
            raise NotImplementedError(f"{name}: output masks on split gate/up halves are not supported")
        self.masked = bool(masked_halves and masked_halves[0])
        tile = 16 if self.kind in MATRIX_KINDS else 1
        for (start, stop), rot in zip(self.rows, self.row_rotations):
            align = math.lcm(tile, 32 if self.has_out_signs else 1, rot)
            if start % align or stop % align:
                raise NotImplementedError(
                    f"{name}: output shard {start}:{stop} crosses a {align}-wide tile/rotation/sign boundary")
        col_align = math.lcm(tile, 32 if self.rot_in > 1 else 1, self.rot_in)
        if self.kind in MATRIX_KINDS and file.block:
            col_align = math.lcm(col_align, file.block)
        if any(v % col_align for v in self.cols):
            raise NotImplementedError(
                f"{name}: input shard {self.cols[0]}:{self.cols[1]} crosses a {col_align}-wide tile/rotation/sign boundary")
        if self.kind in MATRIX_KINDS and (self.full_n % 16 or self.full_k % 16):
            raise NotImplementedError(f"{name}: stored shape {self.full_n} x {self.full_k} is not 16-tile aligned")

    def weight_shape(self) -> tuple[int, ...]:
        if self.kind == "exact":
            return self.n, self.k
        q = -(-self.k // 64)
        if self.kind == "packed":
            return self.n // 16, q, CODES[self.rec["code"]], 4
        return self.n, q * 64

    def weight_dtype(self) -> torch.dtype:
        return {"exact": torch.bfloat16, "packed": torch.int32, "plain8": torch.uint8}[self.kind]

    def part_sizes(self) -> dict[str, int]:
        """Bytes of the transformed local weight and its auxiliary arrays."""
        if self.kind == "exact":
            weight = self.n * self.k * torch.empty((), dtype=torch.bfloat16).element_size()
            scales = 0
        else:
            weight = math.prod(self.weight_shape()) * self.weight_dtype().itemsize
            scales = self.n * SCALES[self.file.version].itemsize
        sign_words = ((self.n + 31) // 32) if self.has_out_signs else 0
        if sign_words and self.masked:
            sign_words *= 2  # output signs then the output-mask bits
        return {
            "weight_q": weight,
            "s_row": scales,
            "sign_in": ((self.k + 31) // 32) * 4 if self.rot_in > 1 else 0,
            "out_signs": sign_words * 4,
        }

    def _segments(self, offset: int, width: int) -> list[Row]:
        found = []
        for start, stop in self.rows:
            a, b = max(start, offset), min(stop, offset + width)
            if a < b:
                found.append((a - offset, b - offset))
        return found

    @staticmethod
    def _join(parts: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
        if not parts:
            raise ValueError("a TP shard cannot be empty")
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)

    def load(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Read and transform only this shard, returning weight_q/s_row/sign_in/out_signs."""
        weights, scales, out_signs, out_masks = [], [], [], []
        c0, c1 = self.cols
        offset = 0
        for rec in self.halves:
            n, k = rec["shape"]
            if k != self.full_k:
                raise ValueError(f"{self.name}: gate/up halves have different input widths")
            rows = self._segments(offset, n)
            offset += n
            if not rows:
                continue
            if self.kind == "exact":
                view = self.file.record_part(self.name, rec, "data", DTYPES[rec["dtype"]], (n, k))
                weight = self._join([view[a:b, c0:c1] for a, b in rows]).to(dtype=torch.bfloat16)
            elif self.kind == "plain8":
                view = self.file.record_part(self.name, rec, "u8", torch.uint8, (n, k))
                weight = quads(self._join([view[a:b, c0:c1] for a, b in rows]))
            else:
                words = CODES[rec["code"]]
                if self.file.version == 1:
                    view = self.file.record_part(self.name, rec, "streams", torch.int32, (n // 16, k // 16, words))
                else:
                    view = self.file.record_part(self.name, rec, "streams", torch.int32, (k // 16, n // 16, words)).transpose(0, 1)
                weight = quads(self._join([view[a // 16:b // 16, c0 // 16:c1 // 16] for a, b in rows]))
            weights.append(weight)
            if self.kind != "exact":
                view = self.file.record_part(self.name, rec, "s_row", SCALES[self.file.version], (n,))
                scales.append(self._join([view[a:b] for a, b in rows]))
            if "out_signs" in rec["parts"]:
                view = self.file.record_part(self.name, rec, "out_signs", torch.int32, ((n + 31) // 32,))
                out_signs.append(self._join([view[a // 32:b // 32] for a, b in rows]))
            if self.masked:
                view = self.file.record_part(self.name, rec, "mask", torch.uint8, (n,))
                bits = []
                for a, b in rows:
                    raw = view[a:b]
                    off = ((1 - raw.view(-1, 32).to(torch.int64)) << torch.arange(32, dtype=torch.int64)).sum(1)
                    bits.append(off.to(torch.uint32).view(torch.int32))
                out_masks.append(self._join(bits))
        if offset != self.full_n:
            raise ValueError(f"{self.name}: stored halves have {offset} rows, expected {self.full_n}")
        empty = torch.empty(0, dtype=torch.int32)
        sign_in = empty
        if self.rot_in > 1:
            sign_name = self.rec["sign_in"]
            view = self.file.part(sign_name, "bits", torch.int32, ((self.full_k + 31) // 32,))
            sign_in = view[c0 // 32:c1 // 32].contiguous()
        joined_signs = self._join(out_signs) if out_signs else empty
        if self.masked:
            joined_signs = torch.cat([joined_signs, self._join(out_masks)])
        return {
            "weight_q": self._join(weights).to(device, copy=True),
            "s_row": (self._join(scales) if scales else empty).to(device, copy=True),
            "sign_in": sign_in.to(device, copy=True),
            "out_signs": joined_signs.to(device, copy=True),
        }


def plan_linear(file: FitqFile, names: list[str], tp_rank: int, tp_size: int,
                input_size_per_partition: int, output_partition_sizes: list[int],
                input_size: int, output_size: int) -> tuple[str, list[MatrixShard]]:
    """Plan vLLM row-, column- or replicated-linear shards in checkpoint order."""
    local_output = sum(output_partition_sizes)
    if input_size_per_partition == input_size and local_output == output_size:
        mode, full_outputs = "replicated", list(output_partition_sizes)
    elif input_size_per_partition != input_size and local_output == output_size:
        mode, full_outputs = "row", list(output_partition_sizes)
        if input_size_per_partition * tp_size != input_size:
            raise ValueError(f"row-parallel input {input_size} is not {tp_size} x {input_size_per_partition}")
    elif input_size_per_partition == input_size and local_output * tp_size == output_size:
        mode, full_outputs = "column", [n * tp_size for n in output_partition_sizes]
    else:
        raise ValueError(
            f"unrecognised vLLM partition: input {input_size_per_partition}/{input_size}, "
            f"outputs {output_partition_sizes}/{output_size}, TP={tp_size}")
    shapes = [tuple(file.tensors[n]["shape"]) for n in names]
    stored, wanted = list(accumulate(s[0] for s in shapes)), list(accumulate(full_outputs))
    if stored[-1] != wanted[-1] or not set(stored) <= set(wanted) or any(s[1] != input_size for s in shapes):
        raise ValueError(f"{names}: file shapes {shapes}, vLLM expects {full_outputs} x {input_size}")
    col = ((tp_rank * input_size_per_partition, (tp_rank + 1) * input_size_per_partition)
           if mode == "row" else (0, input_size))
    shards, occurrence = [], 0
    logical = list(accumulate(full_outputs, initial=0))
    for name, (n, _) in zip(names, shapes):
        start, stop = occurrence, occurrence + n
        occurrence = stop
        rows: list[Row] = [(0, n)]
        if mode == "column":
            rows = []
            for i, local in enumerate(output_partition_sizes):
                a = logical[i] + tp_rank * local
                b = a + local
                lo, hi = max(start, a), min(stop, b)
                if lo < hi:
                    rows.append((lo - start, hi - start))
        shards.append(MatrixShard(file, name, rows, col))
    return mode, shards


__all__ = ["MatrixShard", "align_up", "balanced_bounds", "plan_linear", "quads"]
