"""A smaller copy of the drafter inside a FITQ file. DeepSeek V4.1 Flash 1214 stores it in fp32 although its values are bf16: 53 GiB to read
instead of 27.

    python -m vllm_fitq.drafter_copy MODEL_DIR [OUT.safetensors]

Default: drafter-bf16.safetensors in MODEL_DIR, where the loader looks for it. Elsewhere: FITQ_DRAFTER_COPY=OUT.safetensors for the server.
A tensor goes to bf16 only if nothing is lost."""
import json
import mmap
import os
import struct
import sys

import torch

from .fitqfile import DTYPES, FitqFile, ReadAhead, Shards

NAME = "drafter-bf16.safetensors"


def of_drafter(record: dict) -> bool:
    """Whether a record belongs to the drafter in a model's file. FITQ 2.0 files may give its experts a role of their own, `mtp_experts`."""
    return record.get("role") in ("mtp", "mtp_experts")


def drafter_records(file: FitqFile) -> list[str]:
    return [n for n, r in file.tensors.items() if of_drafter(r) and r["kind"] == "exact"]


class DrafterCopy:
    def __init__(self, path: str, file: FitqFile):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.tensors = json.loads(f.read(size))
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.path, self.base = path, 8 + size
        if self.tensors.pop("__metadata__").get("fitq_signature") != file.meta["signature"]:
            raise ValueError(f"{path} was made from another FITQ file. Delete it or make it again: python -m vllm_fitq.drafter_copy")
        if set(self.tensors) != set(drafter_records(file)) or self.base + max(t["data_offsets"][1] for t in self.tensors.values()) != len(self.map):
            raise ValueError(f"{path} is incomplete. Delete it or make it again: python -m vllm_fitq.drafter_copy")

    @staticmethod
    def find(file: FitqFile) -> "DrafterCopy | None":
        path = os.environ.get("FITQ_DRAFTER_COPY") or os.path.join(os.path.dirname(file.path), NAME)
        if os.path.exists(path):
            return DrafterCopy(path, file)
        if "FITQ_DRAFTER_COPY" in os.environ:
            raise ValueError(f"FITQ_DRAFTER_COPY: {path} does not exist")
        return None

    def read(self, device):
        """(name, tensor on `device`) of every tensor."""
        ahead = ReadAhead(Shards([self.path]), [(self.base + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0]) for t in self.tensors.values()])
        try:
            for name, t in self.tensors.items():
                a, b = t["data_offsets"]
                ahead.taken(self.base + a)
                yield name, torch.frombuffer(bytearray(memoryview(self.map)[self.base + a : self.base + b]), dtype=DTYPES[t["dtype"]]).reshape(t["shape"]).to(device)
        finally:
            ahead.close()


def main():
    file = FitqFile(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(file.path), NAME)
    names = drafter_records(file)
    if not names:
        sys.exit("this file has no unquantized drafter")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    code = {v: k for k, v in DTYPES.items()}
    header, at, kept = {"__metadata__": {"format": "pt", "fitq_signature": file.meta["signature"]}}, 0, 0

    def smaller(name):
        t = file.plain(name, device)
        half = t.to(torch.bfloat16) if t.is_floating_point() else t
        return half if torch.equal(half.to(t.dtype), t) else t

    # Two passes: the header, which needs every type, comes first in the file.
    with file.reading(names):
        for n in names:
            t = smaller(n)
            kept += t.dtype != torch.bfloat16
            header[n] = {"dtype": code[t.dtype], "shape": list(t.shape), "data_offsets": [at, at + t.numel() * t.element_size()]}
            at = header[n]["data_offsets"][1]
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(out + ".part", "wb") as f, file.reading(names):
        f.write(struct.pack("<Q", len(text)) + text)
        for n in names:
            t = smaller(n)
            f.write(t.contiguous().view(torch.uint8).cpu().numpy() if t.dim() else t.reshape(1).view(torch.uint8).cpu().numpy())
        f.flush()
        os.fsync(f.fileno())
    os.replace(out + ".part", out)
    print(f"{out}: {len(names)} tensors, {at / 2**30:.1f} GiB, {kept} of them not in bf16")


if __name__ == "__main__":
    main()
