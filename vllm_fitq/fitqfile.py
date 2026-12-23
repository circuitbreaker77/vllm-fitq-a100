"""Read-only access to a FITQ 1.0 container (FORMAT.md sections 3-6). Payload hashes are not checked here."""
import glob
import json
import math
import mmap
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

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


class ReadAhead:
    """Reads ranges of a file into Linux's file cache a little before they are needed, with several requests in flight: one reader that
    waits for each piece leaves an SSD idle half the time. Whoever needs the data still takes it from the memory map."""

    THREADS, BLOCK, WINDOW = 6, 4 << 20, 4 << 30  # per process; WINDOW bytes ahead of the reader

    def __init__(self, path: str, ranges: list[tuple[int, int]]):
        self.fd = os.open(path, os.O_RDONLY)
        self.blocks, self.end_of, total = [], {}, 0  # blocks: (offset, size, bytes before it)
        for off, size in ranges:
            for at in range(off, off + size, self.BLOCK):
                n = min(self.BLOCK, off + size - at)
                self.blocks.append((at, n, total))
                total += n
            self.end_of[off] = total
        self.next, self.used, self.stop, self.turn = 0, 0, False, threading.Condition()
        self.threads = [threading.Thread(target=self._read, daemon=True) for _ in range(self.THREADS)]
        for t in self.threads:
            t.start()

    def _read(self):
        buffer = memoryview(bytearray(self.BLOCK))
        while True:
            with self.turn:
                self.turn.wait_for(lambda: self.stop or self.next == len(self.blocks) or self.blocks[self.next][2] < self.used + self.WINDOW)
                if self.stop or self.next == len(self.blocks):
                    return
                at, n, _ = self.blocks[self.next]
                self.next += 1
            os.preadv(self.fd, [buffer[:n]], at)  # errors and short reads show up when the data is taken from the map

    def taken(self, offset: int):
        end = self.end_of.get(offset)
        if end is not None and end > self.used:
            with self.turn:
                self.used = max(self.used, end)
                self.turn.notify_all()

    def close(self):
        with self.turn:
            self.stop = True
            self.turn.notify_all()
        for t in self.threads:
            t.join()
        os.close(self.fd)


class Sender:
    """File -> card in two overlapping steps: threads read into one page-locked buffer while the other is on its way to the card."""

    THREADS, SIZE = 6, 64 << 20

    def __init__(self, path: str):
        self.fd = os.open(path, os.O_RDONLY)
        self.pool = ThreadPoolExecutor(self.THREADS)
        self.buffers = [torch.empty(self.SIZE, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.sent = [None, None]  # the event after which a buffer is free again
        self.turn = 0

    def _read(self, view, at):
        while len(view):
            got = os.preadv(self.fd, [view], at)
            if got <= 0:
                raise OSError(f"the file ends at byte {at}")
            view, at = view[got:], at + got

    def send(self, pieces, to: torch.Tensor):
        """pieces: (position in the file, bytes, position in `to`), by rising position in `to`, a uint8 tensor on the card."""
        i, done = 0, 0
        while i < len(pieces):
            start, jobs = pieces[i][2] + done, []
            slot, self.turn = self.turn, 1 - self.turn
            if self.sent[slot] is not None:
                self.sent[slot].synchronize()
            view, end = memoryview(self.buffers[slot].numpy()), start
            while i < len(pieces):
                at, size, dest = pieces[i]
                room = start + self.SIZE - (dest + done)
                if room <= 0:
                    break
                n = min(size - done, room)
                here = dest + done - start
                step = 4 << 20
                jobs += [self.pool.submit(self._read, view[here + k : here + min(k + step, n)], at + done + k) for k in range(0, n, step)]
                end, done = dest + done + n, done + n
                if done == size:
                    i, done = i + 1, 0
            for job in jobs:
                job.result()
            to[start:end].copy_(self.buffers[slot][: end - start], non_blocking=True)
            self.sent[slot] = torch.cuda.Event()
            self.sent[slot].record()

    def close(self):
        for event in self.sent:
            if event is not None:
                event.synchronize()
        self.pool.shutdown()
        os.close(self.fd)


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
        self._base, self._ahead, self._sender = 16 + size, None, None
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

    @contextmanager
    def reading(self, names):
        """Inside this block the records `names` will be read, roughly in this order: fetch them ahead."""
        ranges, seen = [], set()
        for name in names:
            for off, size in self.tensors[name]["parts"].values():
                if size and off not in seen:
                    seen.add(off)
                    ranges.append((self._base + off, size))
        self._ahead = ReadAhead(self.path, ranges)
        try:
            yield
        finally:
            self._ahead.close()
            self._ahead = None
            if self._sender is not None:
                self._sender.close()
                self._sender = None

    def offset(self, name: str, part: str) -> int:
        """Position of a part in the file, in bytes."""
        return self._base + self.tensors[name]["parts"][part][0]

    def part(self, name: str, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        """A CPU view of one part. Callers copy it to the GPU and must not write to it."""
        off, nbytes = self.tensors[name]["parts"][part]
        if self._ahead is not None:
            self._ahead.taken(self._base + off)
        want = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if want != nbytes:
            raise ValueError(f"{name}.{part}: {nbytes} bytes, expected {want}")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only buffer
            return torch.frombuffer(self._map, dtype=dtype, count=math.prod(shape), offset=self._base + off).reshape(shape)

    def send(self, pieces, to: torch.Tensor):
        """Copy raw parts to the card: pieces are (record, part, position in `to`), by rising position; `to` is uint8."""
        ranges = [(self._base + self.tensors[n]["parts"][p][0], self.tensors[n]["parts"][p][1], at) for n, p, at in pieces]
        ranges = [r for r in ranges if r[1]]
        if self._ahead is not None:
            for at, _, _ in ranges:
                self._ahead.taken(at)
        sender = self._sender or Sender(self.path)
        sender.send(ranges, to)
        if self._ahead is not None:
            self._sender = sender  # reading() closes it
        else:
            sender.close()

    def on_card(self, name: str, part: str, dtype: torch.dtype, shape, device) -> torch.Tensor:
        """One part as a tensor on the card."""
        view = self.part(name, part, dtype, shape)
        if view.numel() * view.element_size() < 1 << 20 or torch.device(device).type != "cuda":
            return view.to(device, copy=True)
        out = torch.empty(shape, dtype=dtype, device=device)
        self.send([(name, part, 0)], out.view(torch.uint8).view(-1))
        return out

    def plain(self, name: str, device, dtype=None) -> torch.Tensor:
        """An `exact` or `int8row` record as an ordinary tensor (int8row -> bf16)."""
        rec = self.tensors[name]
        if rec["kind"] == "exact":
            t = self.on_card(name, "data", DTYPES[rec["dtype"]], rec["shape"], device)
            return t if dtype is None else t.to(dtype)
        if rec["kind"] == "int8row":
            rows, dim = rec["shape"]
            scale = self.part(name, "scale", torch.float16, (rows,)).to(device).float()
            u8 = self.on_card(name, "u8", torch.uint8, (rows, dim), device)
            out = torch.empty((rows, dim), dtype=dtype or torch.bfloat16, device=device)
            for i in range(0, rows, 32768):
                s = slice(i, i + 32768)
                out[s] = (u8[s].float() - 128.0) * scale[s, None]
            return out
        if rec["kind"] in ("packed", "plain8"):
            from .unpack import unpack

            return unpack(self, name, device, dtype or torch.bfloat16)
        raise NotImplementedError(f"{name}: kind {rec['kind']} cannot be read as a plain tensor yet")
