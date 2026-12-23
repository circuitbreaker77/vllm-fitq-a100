"""A lookup table stored as one Q6_K tensor in a GGUF file, read row by row from the SSD and decoded on the card.

Q6_K packs 256 numbers into 210 bytes: 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 int8 scales, one fp16 scale.
"""
import os
import struct

import torch

from .quant import ops

ROW, WIDTH, Q6_K = 210, 256, 14
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_tensors(path: str) -> dict[str, tuple[list[int], int, int]]:
    """name -> (shape with the row length first, type, byte offset in the file)."""
    with open(path, "rb") as f:
        num = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
        text = lambda: f.read(num("Q")).decode()

        def skip(kind):
            if kind == 8:
                text()
            elif kind == 9:
                inner, count = num("I"), num("Q")
                if inner in _SIZES:
                    f.seek(_SIZES[inner] * count, 1)
                else:
                    for _ in range(count):
                        skip(inner)
            else:
                f.seek(_SIZES[kind], 1)

        if f.read(4) != b"GGUF" or num("I") not in (2, 3):
            raise ValueError(f"{path}: not a GGUF file of version 2 or 3")
        tensors, keys, align = num("Q"), num("Q"), 32
        for _ in range(keys):
            key, kind = text(), num("I")
            if key == "general.alignment":
                align = num("I")
            else:
                skip(kind)
        found = [(text(), [num("Q") for _ in range(num("I"))], num("I"), num("Q")) for _ in range(tensors)]
        start = -(-f.tell() // align) * align
    return {name: (shape, kind, start + offset) for name, shape, kind, offset in found}


def decode(raw: torch.Tensor, out: torch.Tensor) -> None:
    """raw: uint8 [n, 210] -> out: [n, 256] of any float type, on the same device."""
    n = raw.shape[0]
    low, high = raw[:, :128].view(n, 2, 2, 32), raw[:, 128:192].view(n, 2, 1, 32)
    scales = raw[:, 192:208].contiguous().view(torch.int8).view(n, 16, 1).float()
    unit = raw[:, 208:210].contiguous().view(torch.float16).float()
    nibbles = torch.cat((low & 15, low >> 4), 2)  # [n, 2, 4, 32]: the four groups of 32 numbers in each half
    pairs = torch.cat([(high >> s) & 3 for s in (0, 2, 4, 6)], 2)
    q = (nibbles | pairs << 4).view(n, 16, 16).float() - 32
    out.copy_((q * (scales * unit.unsqueeze(-1))).view(n, WIDTH))


class Q6KTable:
    """Rows [first, first + rows) of the file's only table."""

    def __init__(self, path: str, first: int, rows: int, max_rows: int):
        tensors = gguf_tensors(path)
        if len(tensors) != 1:
            raise ValueError(f"{path}: expected one table, found {len(tensors)} tensors")
        ((self.name, (shape, kind, offset)),) = tensors.items()
        if kind != Q6_K or shape[0] != WIDTH or first + rows > shape[1]:
            raise ValueError(f"{path}: {self.name} is type {kind}, {shape}; need Q6_K rows of {WIDTH} up to row {first + rows}")
        if os.path.getsize(path) < offset + shape[1] * ROW:
            raise ValueError(f"{path}: file is truncated")
        self.path, self.rows, self.base, self.total = path, rows, offset + first * ROW, shape[1]
        self.fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)  # otherwise the kernel reads far more than one row
        # Fixed buffers: a recorded CUDA graph keeps using these addresses.
        self.ids = torch.empty(max_rows, dtype=torch.int32, device="cpu", pin_memory=True)
        self.row_ids = torch.empty(max_rows, dtype=torch.int64, device="cpu")
        self.host = torch.empty(max_rows, ROW, dtype=torch.uint8, device="cpu", pin_memory=True)

    def lookup(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """ids: int32, any shape, on the card -> out: [*ids.shape, 256]; id -1 gives a row of zeros.

        Nothing waits here: the reading is queued on the card's stream as a host function, which a CUDA graph can record. A row number
        outside the table or a read error stops the process, because nobody could catch an exception there."""
        n = ids.numel()
        if n:
            raw = torch.empty(n, ROW, dtype=torch.uint8, device=out.device)
            ops().lookup_rows(self.fd, self.base, self.rows, ids.reshape(-1).contiguous().int(), self.ids, self.row_ids, self.host, raw)
            decode(raw, out.view(n, WIDTH))
