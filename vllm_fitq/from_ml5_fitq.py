"""Turns a Mistral 5 folder in the layout `ml5_fitq_v1` into an ordinary FITQ 1.0 file.

    python -m vllm_fitq.from_ml5_fitq SOURCE_DIR TARGET_DIR

That layout keeps the routed experts as FITQ matrices in files of its own (fitq_t3/layer_*.bin, described by manifest.json) and everything
else unquantized in safetensors. The experts are copied bit by bit; each keeps its own inner size. The large matrices outside the experts
become plain8 (rotated, 8 bits), as in other FITQ files of this architecture; the rest is copied. Layers are numbered as vLLM does, attention
and feed-forward together. Needs one GPU for the rotations, and time for reading and writing the model once.
"""
import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys

import numpy as np
import torch

from .fitqfile import CODES

CONSTANTS = {"t2": (32347 / 256, 32, 8), "t2p5": (32347 / 256, 32, 10), "t3": (32347 / 256, 32, 12), "t3p5": (21.0, 24, 14), "t4": (28.5, 32, 16),
             "t5": (114.5, 32, 20), "t6": (112.5, 32, 24)}  # centre, L, kS
EIGHT = {  # matrices to store as plain8 -> (role, the matrix whose input signs they share); the first two groups by kind of attention
    "linear": {n: ("linear_attn", "attention.wq") for n in ("attention.wq", "attention.wk", "attention.wv", "attention.wo_gate")} | {"attention.wo": ("linear_attn", None)},
    "sparse": {n: ("attn", None) for n in ("attention.wq", "attention.wo")},
    "both": {"ffn.ffn.w1": ("mlp", None), "ffn.ffn.w2": ("mlp", None), "shared_experts.w1": ("shared", None), "shared_experts.w2": ("shared", None)},
}


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def block(n: int, most: int) -> int:
    return min(most, n & -n)


def hadamard(x: torch.Tensor, b: int) -> torch.Tensor:
    """Orthonormal Hadamard transform of every run of b values on the last axis."""
    shape = x.shape
    x = x.reshape(-1, b)
    step = 1
    while step < b:
        x = x.view(-1, b // (2 * step), 2, step)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), 2).view(-1, b)
        step *= 2
    return (x / b**0.5).reshape(shape)


def sign_bits(name: str, n: int) -> np.ndarray:
    """n random bits that depend only on the name."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    bits = np.random.Generator(np.random.PCG64(seed)).integers(0, 2, n, dtype=np.uint8)
    return np.packbits(np.pad(bits, (0, -n % 32)), bitorder="little").view("<u4")


def signs_of(words: np.ndarray, n: int, device) -> torch.Tensor:
    return 1.0 - 2.0 * torch.from_numpy(np.unpackbits(words.view(np.uint8), bitorder="little")[:n].astype(np.float32)).to(device)


def plain8(w: torch.Tensor, sign_in: np.ndarray, sign_out, rot_in: int, rot_out: int):
    """(row scales, bytes) of a matrix in the rotated basis."""
    w = w.cuda().float()
    w = hadamard(w * signs_of(sign_in, w.shape[1], w.device), rot_in)
    if rot_out > 1:
        w = hadamard((w * signs_of(sign_out, w.shape[0], w.device)[:, None]).T.contiguous(), rot_out).T
    scale = (w.abs().amax(1) / 127).half()
    empty = scale == 0
    scale[empty] = 2.0**-14
    codes = (w / scale.float()[:, None]).round().clamp(-127, 127).add(128)
    codes[empty] = 128
    return scale.cpu().numpy(), codes.to(torch.uint8).contiguous().cpu().numpy()


class Shards:
    """The safetensors files, read by position: header once, data when asked."""

    def __init__(self, folder):
        self.where = {}
        for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                for name, t in json.loads(f.read(size)).items():
                    if name != "__metadata__":
                        self.where[name] = (path, 8 + size + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0], t["dtype"], t["shape"])

    def raw(self, name) -> np.ndarray:
        path, at, size, _, _ = self.where[name]
        return np.fromfile(path, np.uint8, size, offset=at)

    def matrix(self, name) -> torch.Tensor:
        _, _, _, dtype, shape = self.where[name]
        return torch.from_numpy(self.raw(name)).view({"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dtype]).view(shape)


def role_of(name: str) -> str:
    if name.startswith("mtp_"):
        return "mtp"
    if name.startswith(("vision_", "patch_merger", "pre_mm_projector")):
        return "vision"
    if name == "tok_embeddings.weight":
        return "embedding"
    if "gate." in name or "router_biases" in name:
        return "router"
    return "norms" if "norm" in name else "exact_misc"


class Plan:
    """All records of the new file, each with a function that delivers its parts."""

    def __init__(self, source):
        from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers

        self.shards, self.records, self.make = Shards(source), {}, {}
        with open(os.path.join(source, "params.json")) as f:
            self.params = json.load(f)
        self.pattern = self.params["hybrid_layer_pattern"]
        self.blocks = blocks_of_sublayers(self.pattern)
        folder = os.path.dirname(glob.glob(os.path.join(source, "*", "manifest.json"))[0])
        with open(os.path.join(folder, "manifest.json")) as f:
            self.manifest = json.load(f)
        if self.manifest["format"] != "ml5_fitq_v1":
            raise ValueError(f"unknown layout {self.manifest['format']}")
        for key, layer in self.manifest["layers"].items():
            self.experts(folder, key, layer)
        for name in self.shards.where:
            self.tensor(name)

    def add(self, name, record, parts: dict[str, int], make):
        if name in self.records:
            raise ValueError(f"two tensors would be called {name}")
        self.records[name] = record | {"parts": {p: [0, n] for p, n in sorted(parts.items())}}
        self.make[name] = make

    def add_signs(self, name, layer, n, rot, words):
        self.add(name, dict(kind="signs", layer=layer, role="signs", shape=[n], n=n, block=rot), {"bits": (n + 31) // 32 * 4}, lambda: {"bits": words()})

    def experts(self, folder, key, layer):
        """Matrices w1 (called gate_up in FITQ files, here without a gate) and w2 (down) of every expert."""
        mtp = key == "mtp"
        base, short = ("mtp_layers.0", "MTP") if mtp else (f"layers.{key}", f"L{key}")
        number, role = (-1, "mtp") if mtp else (int(key), "experts")
        path, d, rot = os.path.join(folder, layer["file"]), layer["hidden_size"], layer["shared_w1_rot_in"]
        read = lambda at, size: (lambda: np.fromfile(path, np.uint8, size, offset=at))
        self.add_signs(f"{short}.in.experts.gate_up", number, d, rot, read(layer["shared_w1_sign_in_off"], d // 32 * 4))
        for e in layer["experts"]:
            inner = e["I"]
            self.add_signs(f"{short}.in.experts.{e['e']}.down", number, inner, e["rot_w2_in"], read(e["w2_isign_off"], inner // 32 * 4))
            for part, w, n, k, rots, sign in (("gate_up", "w1", inner, d, (rot, e["rot_w1_out"]), "gate_up"), ("down", "w2", d, inner, (e["rot_w2_in"], e["rot_w2_out"]), f"{e['e']}.down")):
                code = e[f"{w}_code"]
                centre, window, bits = CONSTANTS[code]
                sizes = {"streams": n // 16 * (k // 16) * CODES[code] * 4, "s_row": 2 * n, "out_signs": n // 32 * 4}
                places = {"streams": e[f"{w}_off"], "s_row": e[f"{w}_srow_off"], "out_signs": e[f"{w}_osign_off"]}
                parts = {p: read(places[p], sizes[p]) for p in sizes}
                self.add(f"{base}.experts.{e['e']}.{part}", dict(kind="packed", layer=number, role=role, shape=[n, k], code=code, effort=self.manifest["effort"], unit=e[f"{w}_unit"],
                         centre=centre, L=window, kS=bits, V=4, rot_in=rots[0], rot_out=rots[1], sign_in=f"{short}.in.experts.{sign}"), sizes, lambda parts=parts: {p: f() for p, f in parts.items()})

    def tensor(self, name):
        _, _, size, dtype, shape = self.shards.where[name]
        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        number, new = -1, name
        if m:
            number = self.blocks[int(m[1])]
            new = f"layers.{number}.{m[2]}"
        inner = name.removesuffix(".weight").removeprefix(f"layers.{m[1]}." if m else "mtp_layers.0.")
        kind = "linear" if m and self.pattern[int(m[1])] == "M" else "sparse"
        found = (EIGHT[kind] | EIGHT["both"]).get(inner) if m or name.startswith("mtp_layers.0.") else None
        if name == "output.weight":
            found = ("head", None)
        if found is None:
            self.add(new, dict(kind="exact", layer=number, role=role_of(name), shape=shape, dtype=dtype), {"data": size}, lambda: {"data": self.shards.raw(name)})
            return
        role, group = found
        n, k = shape
        rot_in, rot_out = block(k, 1024), 1 if role == "head" else block(n, 128)
        short = "HEAD.in.lm_head" if role == "head" else f"{f'L{number}' if m else 'MTP'}.in.{group or inner}"
        if short not in self.records:
            self.add_signs(short, number, k, rot_in, lambda: sign_bits(short, k))
        parts = {"u8": n * k, "s_row": 2 * n} | ({"out_signs": (n + 31) // 32 * 4} if rot_out > 1 else {})

        def make():
            out = sign_bits(new, n) if rot_out > 1 else None
            scale, codes = plain8(self.shards.matrix(name), sign_bits(short, k), out, rot_in, rot_out)
            return {"u8": codes, "s_row": scale} | ({"out_signs": out} if rot_out > 1 else {})

        self.add(new, dict(kind="plain8", layer=number, role=role if m or role == "head" else "mtp", shape=shape, rot_in=rot_in, rot_out=rot_out, sign_in=short), parts, make)


def write(plan: Plan, source: str, target: str):
    os.makedirs(target)
    others = [f for f in sorted(os.listdir(source)) if f in ("params.json", "tekken.json", "config.json", "NOTICE") or f.upper().startswith("LICENSE")]
    for f in others:
        shutil.copyfile(os.path.join(source, f), os.path.join(target, f))
    digest = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    end = 0
    for name in sorted(plan.records):
        for part in plan.records[name]["parts"].values():
            part[0] = math.ceil(end / 64) * 64
            end = sum(part)
    zeros = "0" * 64
    meta = {"activation_route": "a8", "converter": {"from": "ml5_fitq_v1", "tool": "vllm_fitq.from_ml5_fitq"}, "experts_per_token": plan.params["moe"]["num_experts_per_tok"],
            "names": {"embedding": "tok_embeddings.weight", "experts": "experts", "head": "output.weight", "layers": "layers."}, "num_experts": plan.params["moe"]["num_experts"],
            "partial": None, "signature": zeros, "snapshot": "1.0", "source_files": {f: {"bytes": os.path.getsize(os.path.join(target, f)), "sha256": digest(os.path.join(target, f))} for f in others},
            "tensor_sha256": dict.fromkeys(plan.records, zeros), "weights_sha256": zeros}
    text = lambda: canonical({"format": "FITQ", "version": 1, "meta": meta, "tensors": plan.records})
    room = math.ceil((16 + len(text())) / 64) * 64 - 16  # the hashes have a fixed length: the size is known before them
    path = os.path.join(target, "model.fitq")
    with open(path + ".part", "wb") as f:
        shown = 0
        for i, name in enumerate(sorted(plan.records)):
            made, h = plan.make[name](), hashlib.sha256()
            for part, (at, size) in plan.records[name]["parts"].items():
                data = memoryview(np.ascontiguousarray(made[part])).cast("B")
                if len(data) != size:
                    raise ValueError(f"{name}.{part}: {len(data)} bytes, expected {size}")
                h.update(data)
                f.seek(16 + room + at)
                f.write(data)
            meta["tensor_sha256"][name] = h.hexdigest()
            if f.tell() - shown > 10e9:
                shown = f.tell()
                print(f"{shown / 1e9:.0f} of {end / 1e9:.0f} GB, {name}", flush=True)
        meta["weights_sha256"] = hashlib.sha256(canonical({"tensor_sha256": meta["tensor_sha256"], "tensors": plan.records}).encode()).hexdigest()
        meta["signature"] = hashlib.sha256(text().encode()).hexdigest()
        header = text().encode()
        f.seek(0)
        f.write(struct.pack("<4sIQ", b"FITQ", 1, room) + header.ljust(room))
    os.rename(path + ".part", path)


if __name__ == "__main__":
    source, target = sys.argv[1:]
    write(Plan(source), source, target)
