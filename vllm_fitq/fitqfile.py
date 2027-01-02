# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Read-only access to FITQ models: one .fitq file (FITQ 1.0) or a folder of safetensors with fitq_manifest.json (FITQ 2.0).

Both come out as the same records. Where the two store something differently, the difference ends here: `s_row()` and `streams()`.
Payload hashes are not checked."""
import bisect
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

# code -> words per 16x16 tile, by format version
CODES1 = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
CODES2 = {"fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14, "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28,
          "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48}
CODES = {**CODES1, **CODES2}
DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32, "U32": torch.uint32,
    "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
}
MANIFEST = "fitq_manifest.json"
SCALES = {1: torch.float16, 2: torch.float32}  # row scales, by format version
KINDS = {"packed", "plain8", "int8row", "packedrow", "exact", "signs"}


# Curiosities of single files, by `meta.signature`. up_rot_out: the two halves of every `gate_up` use different output rotations. A
# record has room for one (FORMAT.md 7.2) and gives the gate half's; this is the up half's.
# 2aaaa1fc...: karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4, seen by comparing with the original weights.
CURIOSITIES = {"2aaaa1fc8ee06acf7feb9f4fec407a47126bcb866cba0631c0eb8a852953d567": {"up_rot_out": 128}}


FEATURES = {"output_mask"}  # `required_features` of FITQ 2.0 files that this plugin has


class Shards:
    """The files of a model, addressed as if they followed each other. No tensor crosses from one file into the next."""

    def __init__(self, paths: list[str]):
        self.paths, self.starts, at = list(paths), [], 0
        for path in self.paths:
            self.starts.append(at)
            at += os.path.getsize(path)

    def locate(self, at: int) -> tuple[int, int]:
        """(number of the file, position in it)"""
        i = bisect.bisect_right(self.starts, at) - 1
        return i, at - self.starts[i]

    def open(self) -> list[int]:
        return [os.open(path, os.O_RDONLY) for path in self.paths]


class ReadAhead:
    """Reads ranges of a file into Linux's file cache a little before they are needed, with several requests in flight: one reader that
    waits for each piece leaves an SSD idle half the time. Whoever needs the data still takes it from the memory map."""

    THREADS, BLOCK, WINDOW = 6, 4 << 20, 4 << 30  # per process; WINDOW bytes ahead of the reader

    def __init__(self, shards: Shards, ranges: list[tuple[int, int]]):
        self.shards, self.fds = shards, shards.open()
        self.blocks, self.end_of, total = [], {}, 0  # blocks: (offset, size, bytes before it)
        for off, size in ranges:
            for at in range(off, off + size, self.BLOCK):
                n = min(self.BLOCK, off + size - at)
                self.blocks.append((at, n, total))
                total += n
            self.end_of[off] = total
        self.next, self.used, self.stop, self.turn = 0, 0, False, threading.Condition()
        self.total, self.read = total, 0  # bytes in all, bytes read so far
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
            i, at = self.shards.locate(at)
            os.preadv(self.fds[i], [buffer[:n]], at)  # errors and short reads show up when the data is taken from the map
            with self.turn:
                self.read += n

    def report(self, every: float, tell):
        """Calls tell(bytes loaded, bytes in all) every so many seconds until close()."""
        def run():
            while True:
                with self.turn:
                    if self.turn.wait_for(lambda: self.stop, every):
                        return
                    done = min(self.read, self.used)  # not what was only read ahead
                tell(done, self.total)

        self.threads.append(threading.Thread(target=run, daemon=True))
        self.threads[-1].start()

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
        for fd in self.fds:
            os.close(fd)


class Sender:
    """File -> card in two overlapping steps: threads read into one page-locked buffer while the other is on its way to the card."""

    THREADS, SIZE = 6, 64 << 20

    def __init__(self, shards: Shards):
        self.shards, self.fds = shards, shards.open()
        self.pool = ThreadPoolExecutor(self.THREADS)
        self.buffers = [torch.empty(self.SIZE, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.sent = [None, None]  # the event after which a buffer is free again
        self.turn = 0

    def _read(self, view, at):
        i, at = self.shards.locate(at)
        while len(view):
            got = os.preadv(self.fds[i], [view], at)
            if got <= 0:
                raise OSError(f"{self.shards.paths[i]} ends at byte {at}")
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
        for fd in self.fds:
            os.close(fd)


class FitqFile:
    """version: 1 or 2. block: inputs that share one activation scale; 0 if all inputs of a token do (FITQ 1.0)."""

    def __init__(self, path: str):
        self._ahead, self._sender = None, None
        manifest = os.path.join(path, MANIFEST) if os.path.isdir(path) else path
        if os.path.basename(manifest) == MANIFEST and os.path.exists(manifest):
            self._open2(manifest)
        else:
            self._open1(path)
        self.names = self.meta["names"]
        if self.meta.get("partial") is not None or self.meta.get("trim") is not None:
            raise ValueError(f"{self.path}: only a part of a model")
        codes = CODES1 if self.version == 1 else CODES2
        for name, rec in self.tensors.items():
            if rec["kind"] not in KINDS:
                raise ValueError(f"{name}: unknown kind {rec['kind']}")
            if rec.get("code") is not None and rec["code"] not in codes:
                raise ValueError(f"{name}: unknown code {rec['code']}")

    def _open1(self, path: str):
        if os.path.isdir(path):
            found = glob.glob(os.path.join(path, "*.fitq"))
            if len(found) != 1:
                raise ValueError(f"{path}: expected {MANIFEST} (FITQ 2.0) or exactly one .fitq file (FITQ 1.0), found {len(found)}")
            path = found[0]
        self.path, self.version, self.block = path, 1, 0
        with open(path, "rb") as f:
            magic, version, size = struct.unpack("<4sIQ", f.read(16))
            if magic != b"FITQ" or version != 1:
                raise ValueError(f"{path}: not a FITQ version 1 file")
            header = json.loads(f.read(size))
        if header.get("format") != "FITQ" or header.get("version") != 1:
            raise ValueError(f"{path}: unsupported header")
        self._map([path])
        self.meta, self.tensors = header["meta"], header["tensors"]
        end = 0
        for rec in self.tensors.values():
            rec["parts"] = {p: (16 + size + at, n) for p, (at, n) in rec["parts"].items()}
            end = max([end] + [at + n for at, n in rec["parts"].values()])
        if max(end, 16 + size) != len(self._maps[0]):
            raise ValueError(f"{path}: file size does not match its header (truncated?)")
        up = CURIOSITIES.get(self.meta.get("signature"), {}).get("up_rot_out")
        if up:
            for name, rec in self.tensors.items():
                if name.endswith(".gate_up") and rec["kind"] != "signs":
                    rec["up_rot_out"] = up

    def _open2(self, path: str):
        with open(path) as f:
            header = json.load(f)
        if header.get("format") != "FITQ" or header.get("version") != 2 or header.get("tile_order") != "input_major":
            raise ValueError(f"{path}: not a FITQ version 2 manifest")
        self.path, self.version, self.meta, self.tensors = path, 2, header["meta"], header["tensors"]
        if unknown := set(self.meta.get("required_features") or ()) - FEATURES:
            raise NotImplementedError(f"{path}: needs features this plugin does not have: {sorted(unknown)} (it has {sorted(FEATURES)})")
        self.block = self.meta.get("a8_block_size", 128)
        if self.block != 128:
            raise NotImplementedError(f"{path}: activation blocks of {self.block}, only 128 is supported")
        files = [os.path.join(os.path.dirname(path), s["file"]) for s in self.meta["shards"]]
        for file, s in zip(files, self.meta["shards"]):
            if not os.path.exists(file) or os.path.getsize(file) != s["bytes"]:
                raise ValueError(f"{file}: missing or not {s['bytes']} bytes long (incomplete download?)")
        self._map(files)
        where = []
        for start, data in zip(self._shards.starts, self._maps):
            size = struct.unpack("<Q", data[:8])[0]
            where.append({n: (start + 8 + size + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0])
                          for n, t in json.loads(data[8 : 8 + size]).items() if n != "__metadata__"})
        for rec in self.tensors.values():
            rec["parts"] = {p: where[rec["shard"]][n] for p, n in rec["parts"].items()}
        self._join_masks()
        if self.meta["names"]["layers"].startswith("model.language_model.layers.") and self.meta.get("model", {}).get("model_type") == "nemochonk":
            from .nemochonk_names import to_original

            self.tensors = to_original(self.tensors, self.meta["names"])
        self._usual_names(os.path.dirname(path))

    def _join_masks(self):
        """The feature `output_mask`: the matrix X is stored as `X.pre_mask`, and `X.output_mask` has a byte per output: 1, or 0 for an output that is
        always 0, after the output rotation. The mask becomes a part of the matrix. FORMAT.md does not describe the feature; this follows the loader
        that comes with the checkpoint of issue #1."""
        tensors, pre, off = self.tensors, ".pre_mask", ".output_mask"
        stems = {n.removesuffix(pre) for n in tensors if n.endswith(pre)}
        if stems != {n.removesuffix(off) for n in tensors if n.endswith(off)} or bool(stems) != ("output_mask" in (self.meta.get("required_features") or ())):
            raise ValueError(f"{self.path}: output masks and their matrices do not match")
        for stem in stems:
            rec, mask = tensors.pop(stem + pre), tensors.pop(stem + off)
            if stem in tensors or rec["kind"] not in ("packed", "plain8") or (mask["kind"], mask["dtype"], mask["shape"]) != ("exact", "U8", rec["shape"][:1]):
                raise ValueError(f"{stem}: unusable output mask")
            if rec["rot_out"] <= 1 or rec["shape"][0] % 128:
                raise NotImplementedError(f"{stem}: an output mask without an output rotation, or {rec['shape'][0]} outputs")
            tensors[stem] = {**rec, "parts": {**rec["parts"], "mask": mask["parts"]["data"]}}

    def off_bits(self, name: str) -> torch.Tensor:
        """The outputs of a matrix that are always 0, as bits: int32 [outputs / 32], in the order of its signs."""
        mask = self.part(name, "mask", torch.uint8, (self.tensors[name]["shape"][0],))
        if mask.max() > 1:
            raise ValueError(f"{name}: an output mask may only hold 0 and 1")
        bits = (1 - mask.view(-1, 32).to(torch.int64)) << torch.arange(32)
        return bits.sum(1).to(torch.uint32).view(torch.int32)

    def _usual_names(self, folder: str):
        """The format leaves names, roles and the storage of experts to the writer. Turn what we have seen into what 1.0 files do:
        `names` without placeholders; the role `mtp` for the drafter; experts as `{e}.gate_up` and `{e}.down`, gate above up in one matrix."""
        names, tensors = self.meta["names"], self.tensors
        start = names["layers"] = names["layers"].split("{")[0]
        if "{" in names["experts"]:
            names["experts"] = names["experts"].removeprefix(start).split("{expert}")[0].replace("{layer}.", "").strip(".")
        if not any(str(r.get("role")).startswith("mtp") for r in tensors.values()):
            count = None
            if os.path.exists(config := os.path.join(folder, "config.json")):
                with open(config) as f:
                    config = json.load(f)
                count = config.get("text_config", config).get("num_hidden_layers")
            for name, rec in tensors.items():  # drafting layers have a name of their own, or numbers after the model's
                number = name[len(start):].split(".")[0] if name.startswith(start) else ""
                if rec["kind"] != "signs" and (name.startswith("mtp") or count and number.isdigit() and int(number) >= count):
                    rec["role"] = "mtp"
        for name in [n for n in tensors if ".experts." in n]:
            base, _, leaf = name.partition(".experts.")
            e, _, leaf = leaf.partition(".")
            to = f"{base}.experts.{e}"
            if leaf in ("down_proj.weight", "w2.weight") and tensors[name]["kind"] in ("packed", "plain8"):
                tensors[f"{to}.down"] = tensors.pop(name)
            elif leaf == "w1.weight" and tensors[name]["kind"] in ("packed", "plain8"):
                tensors[f"{to}.gate_up"] = tensors.pop(name)  # experts without a gate
            elif leaf == "gate_proj.weight" and tensors[name]["kind"] in ("packed", "plain8"):
                gate, up = tensors.pop(name), tensors.pop(f"{to}.up_proj.weight")
                same = ("kind", "code", "unit", "sign_in", "shape", "rot_in", "rot_out")
                if any(gate.get(k) != up.get(k) for k in same) or "mask" in {*gate["parts"], *up["parts"]} or gate["shape"][0] % 128:
                    raise NotImplementedError(f"{to}: gate and up are stored differently")
                n, k = gate["shape"]
                tensors[f"{to}.gate_up"] = {**gate, "shape": [2 * n, k], "halves": (gate, up), "parts": {p: (None, 2 * size) for p, (_, size) in gate["parts"].items()}}

    def halves(self, name: str) -> tuple:
        """The stored records behind a name: itself, or gate and up of an expert that stores them apart. Their outputs follow each other."""
        return self.tensors[name].get("halves", (self.tensors[name],))

    def _map(self, paths: list[str]):
        self._shards, self._maps = Shards(paths), []
        for path in paths:
            with open(path, "rb") as f:
                self._maps.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))

    def __reduce__(self):
        return FitqFile, (self.path,)  # vLLM pickles its config into worker processes: reopen there

    @contextmanager
    def reading(self, names, tell=None, every: float = 10):
        """Inside this block the records `names` will be read, roughly in this order: fetch them ahead. `tell`: see ReadAhead.report()."""
        ranges, seen = [], set()
        for name in names:
            for rec in self.halves(name):
                for off, size in rec["parts"].values():
                    if size and off not in seen:
                        seen.add(off)
                        ranges.append((off, size))
        self._ahead = ReadAhead(self._shards, ranges)
        if tell is not None:
            self._ahead.report(every, tell)
        try:
            yield
        finally:
            self._ahead.close()
            self._ahead = None
            if self._sender is not None:
                self._sender.close()
                self._sender = None

    def where(self, name: str, part: str) -> tuple[str, int]:
        """The file that holds a part, and the part's position in it in bytes."""
        i, at = self._shards.locate(self.tensors[name]["parts"][part][0])
        return self._shards.paths[i], at

    def part(self, name: str, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        """A CPU view of one part. Callers copy it to the GPU and must not write to it."""
        halves = self.halves(name)
        if len(halves) > 1:
            if part == "streams":
                raise ValueError(f"{name}: two matrices, use streams()")
            return torch.cat([self._part(name, h, part, dtype, (shape[0] // 2, *shape[1:])) for h in halves])
        return self._part(name, halves[0], part, dtype, shape)

    def record_part(self, name: str, rec: dict, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        """A CPU view of one physical record, without joining separate gate/up halves."""
        return self._part(name, rec, part, dtype, shape)

    def _part(self, name: str, rec: dict, part: str, dtype: torch.dtype, shape) -> torch.Tensor:
        off, nbytes = rec["parts"][part]
        if self._ahead is not None:
            self._ahead.taken(off)
        want = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if want != nbytes:
            raise ValueError(f"{name}.{part}: {nbytes} bytes, expected {want}")
        i, at = self._shards.locate(off)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only buffer
            return torch.frombuffer(self._maps[i], dtype=dtype, count=math.prod(shape), offset=at).reshape(shape)

    def send(self, pieces, to: torch.Tensor):
        """Copy raw parts to the card: pieces are (record, part, position in `to`), by rising position; `to` is uint8."""
        ranges = []
        for n, p, at in pieces:
            for rec in self.halves(n):
                off, size = rec["parts"][p]
                if size:
                    ranges.append((off, size, at))
                at += size
        if self._ahead is not None:
            for at, _, _ in ranges:
                self._ahead.taken(at)
        sender = self._sender or Sender(self._shards)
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

    def s_row(self, name: str) -> torch.Tensor:
        """The row scales of a matrix on the CPU, in SCALES[version]."""
        return self.part(name, "s_row", SCALES[self.version], (self.tensors[name]["shape"][0],))

    def streams(self, name: str, device) -> torch.Tensor:
        """The tiles of a packed matrix: int32 [outputs / 16, inputs / 16, words]."""
        rec = self.tensors[name]
        n, k, words = rec["shape"][0] // 16, rec["shape"][1] // 16, CODES[rec["code"]]
        if self.version == 1:
            return self.on_card(name, "streams", torch.int32, (n, k, words), device)
        halves = self.halves(name)
        if len(halves) == 1:
            return self.on_card(name, "streams", torch.int32, (k, n, words), device).transpose(0, 1)
        return torch.cat([self._part(name, h, "streams", torch.int32, (k, n // 2, words)).to(device).transpose(0, 1) for h in halves])

    def plain(self, name: str, device, dtype=None) -> torch.Tensor:
        """A record as an ordinary tensor (all kinds but `exact` -> bf16)."""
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
        if rec["kind"] == "packedrow":
            from .unpack import unpack_rows

            return unpack_rows(self, name, device, dtype or torch.bfloat16)
        raise NotImplementedError(f"{name}: kind {rec['kind']} cannot be read as a plain tensor yet")
