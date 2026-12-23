"""Read-only access to a FITQ 1.0 container (FORMAT.md sections 3-6). Payload hashes are not checked here."""
import glob
import json
import math
import mmap
import os
import struct

import torch

# code -> words per 16x16 tile
CODES = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32,
    "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
}
KINDS = {"packed", "plain8", "int8row", "packedrow", "exact", "signs"}


# Curiosities of single files, by `meta.signature`. up_rot_out: the two halves of every `gate_up` use different output rotations. A
# record has room for one (FORMAT.md 7.2) and gives the gate half's; this is the up half's.
# 2aaaa1fc...: karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4, seen by comparing with the original weights.
CURIOSITIES = {"2aaaa1fc8ee06acf7feb9f4fec407a47126bcb866cba0631c0eb8a852953d567": {"up_rot_out": 128}}


class FitqFile:
    def __init__(self, path: str):
        if os.path.isdir(path):
            found = glob.glob(os.path.join(path, "*.fitq"))
            if len(found) != 1:
                raise ValueError(f"{path}: expected exactly one .fitq file, found {len(found)}")
            path = found[0]
        self.path = path
        with open(path, "rb") as f:
            magic, version, size = struct.unpack("<4sIQ", f.read(16))
            if magic != b"FITQ" or version != 1:
                raise ValueError(f"{path}: not a FITQ version 1 file")
            header = json.loads(f.read(size))
            self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._base = 16 + size
        self.meta, self.tensors = header["meta"], header["tensors"]
        self.names = self.meta["names"]
        if header.get("format") != "FITQ" or header.get("version") != 1:
            raise ValueError(f"{path}: unsupported header")
        if self.meta.get("partial") is not None:
            raise ValueError(f"{path}: partial file, not a complete model")
        up = CURIOSITIES.get(self.meta.get("signature"), {}).get("up_rot_out")
        if up:
            for name, rec in self.tensors.items():
                if name.endswith(".gate_up") and rec["kind"] != "signs":
                    rec["up_rot_out"] = up
        end = 0
        for name, rec in self.tensors.items():
            if rec["kind"] not in KINDS:
                raise ValueError(f"{name}: unknown kind {rec['kind']}")
            if rec.get("code") is not None and rec["code"] not in CODES:
                raise ValueError(f"{name}: unknown code {rec['code']}")
            end = max([end] + [o + n for o, n in rec["parts"].values()])
        if self._base + end != len(self._map):
            raise ValueError(f"{path}: file size does not match its header (truncated?)")

    def __reduce__(self):
        return FitqFile, (self.path,)  # vLLM pickles its config into worker processes: reopen there

    def offset(self, name: str, part: str) -> int:
        """Position of a part in the file, in bytes."""
        return self._base + self.tensors[name]["parts"][part][0]

    def part(self, name: str, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        """A CPU view of one part. Callers copy it to the GPU and must not write to it."""
        off, nbytes = self.tensors[name]["parts"][part]
        want = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if want != nbytes:
            raise ValueError(f"{name}.{part}: {nbytes} bytes, expected {want}")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only buffer
            return torch.frombuffer(self._map, dtype=dtype, count=math.prod(shape), offset=self._base + off).reshape(shape)

    def plain(self, name: str, device, dtype=None) -> torch.Tensor:
        """An `exact` or `int8row` record as an ordinary tensor (int8row -> bf16)."""
        rec = self.tensors[name]
        if rec["kind"] == "exact":
            t = self.part(name, "data", DTYPES[rec["dtype"]], rec["shape"]).to(device, copy=True)
            return t if dtype is None else t.to(dtype)
        if rec["kind"] == "int8row":
            rows, dim = rec["shape"]
            scale = self.part(name, "scale", torch.float16, (rows,)).to(device).float()
            u8 = self.part(name, "u8", torch.uint8, (rows, dim)).to(device)
            out = torch.empty((rows, dim), dtype=dtype or torch.bfloat16, device=device)
            for i in range(0, rows, 32768):
                s = slice(i, i + 32768)
                out[s] = (u8[s].float() - 128.0) * scale[s, None]
            return out
        if rec["kind"] in ("packed", "plain8"):
            from .unpack import unpack

            return unpack(self, name, device, dtype or torch.bfloat16)
        raise NotImplementedError(f"{name}: kind {rec['kind']} cannot be read as a plain tensor yet")
