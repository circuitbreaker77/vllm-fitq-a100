# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Small published weight changes, applied while the model runs: FITQ_EDIT=FILE_OR_FOLDER.

Both kinds only need a matrix's input or output, so they work on any quantization of it, and on unquantized matrices:

    directions   W' = W - s * B * B^T * W    ->  y' = y - s * B * (B^T y)      B [outputs, k] holds k orthonormal directions
    LoRA         W' = W + scale * B * A      ->  y' = y + scale * B * (A x)

Layouts, recognized by their tensor names:
    basis.layer{N}, strength.layer{N}.{module}      directions, one strength per matrix
    B.{N}, s.{N}                                    directions, one strength each, for every matrix of block N that writes the hidden state
    ...layers.{N}.{module}.lora_A.weight, .lora_B   a PEFT adapter with its adapter_config.json"""
import copy
import json
import math
import os
import pathlib
import re

import torch
from safetensors import safe_open
from torch import nn

from .quant import ops

# Matrices that write into the hidden state, for the layout that does not name them. Mistral 5.
WRITERS = ("attention.wo", "shared_experts.w2", "routed_expert_up_proj", "ffn.ffn.w2")


def edit_file(path: str) -> pathlib.Path:
    p = pathlib.Path(path)
    if not p.is_dir():
        return p
    if (p / "adapter_model.safetensors").exists():
        return p / "adapter_model.safetensors"
    found = [f for f in sorted(p.glob("*.safetensors")) if not re.search(r"-\d{5}-of-\d{5}", f.name) and f.name != "model.safetensors"]
    if len(found) != 1:
        raise ValueError(f"FITQ_EDIT={path}: {len(found)} possible files in this folder, name one of them: {[f.name for f in found]}")
    return found[0]


class Edit:
    """`matrices`: record name -> (reads the output?, P, Q), for y' = y + (y or x) @ P @ Q^T."""

    def __init__(self, path: str, file):
        self.path, self.file, self.matrices = str(edit_file(path)), file, {}
        with safe_open(self.path, "pt") as f:
            t = {n: f.get_tensor(n).float() for n in f.keys()}
        if any(".lora_" in n for n in t):
            self._lora(t)
        elif any(n.startswith("basis.layer") for n in t):
            self._named_directions(t)
        elif any(re.fullmatch(r"B\.\d+", n) for n in t):
            self._block_directions(t)
        else:
            raise ValueError(f"{self.path}: unknown layout, tensors like {sorted(t)[:3]}")

    @staticmethod
    def from_environment(file) -> "Edit | None":
        path = os.environ.get("FITQ_EDIT")
        return Edit(path, file) if path else None

    def layer_of(self, record: str) -> int:
        return int(record[len(self.file.names["layers"]):].split(".")[0])

    def _add(self, layer, module, on_output, p, q):
        name = f"{self.file.names['layers']}{layer}.{module}.weight"
        if f".{self.file.names.get('experts')}." in name:
            raise NotImplementedError(f"{self.path}: changes single experts ({module}), which is not supported")
        rec = self.file.tensors.get(name)
        if rec is None:
            raise ValueError(f"{self.path}: the model file has no matrix {name}")
        n, k = rec["shape"]
        if p.shape[0] != (n if on_output else k) or q.shape[0] != n or p.shape[1] != q.shape[1]:
            raise ValueError(f"{self.path}: made for another model? {name} is {n} x {k}, the edit has {tuple(p.shape)} and {tuple(q.shape)}")
        self.matrices[name] = on_output, p.contiguous(), q.contiguous()

    def _directions(self, layer, module, basis, strength):
        if (basis.T @ basis - torch.eye(basis.shape[1])).abs().max() > 1e-4:
            raise ValueError(f"{self.path}: the directions of layer {layer} are not orthonormal")
        self._add(layer, module, True, basis, -basis * strength)

    def _named_directions(self, t):
        for name in sorted(t):
            if m := re.fullmatch(r"strength\.layer(\d+)\.(.+)", name):
                self._directions(int(m[1]), m[2], t[f"basis.layer{m[1]}"], t[name])
            elif not re.fullmatch(r"basis\.layer\d+", name):
                raise ValueError(f"{self.path}: unknown entry {name}")

    def _block_directions(self, t):
        for name in sorted(t):
            if m := re.fullmatch(r"B\.(\d+)", name):
                here = [w for w in WRITERS if f"{self.file.names['layers']}{m[1]}.{w}.weight" in self.file.tensors]
                if not here:
                    raise ValueError(f"{self.path}: names no matrices, and block {m[1]} of this model has none of {WRITERS}")
                for module in here:
                    self._directions(int(m[1]), module, t[name], t[f"s.{m[1]}"])
            elif not re.fullmatch(r"s\.\d+", name):
                raise ValueError(f"{self.path}: unknown entry {name}")

    def _lora(self, t):
        config = pathlib.Path(self.path).with_name("adapter_config.json")
        if not config.exists():
            raise ValueError(f"{self.path}: a LoRA adapter needs its adapter_config.json next to it")
        c = json.loads(config.read_text())
        odd = [k for k in ("use_dora", "fan_in_fan_out", "modules_to_save", "alpha_pattern", "rank_pattern", "layer_replication") if c.get(k)]
        if odd or c.get("bias", "none") != "none":
            raise NotImplementedError(f"{self.path}: adapter options not supported: {odd or 'bias'}")
        pairs = {}
        for name, value in t.items():
            m = re.search(r"\blayers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight$", name)
            if m is None:
                raise NotImplementedError(f"{self.path}: cannot place {name}")
            pairs.setdefault((int(m[1]), m[2]), {})[m[3]] = value
        for (layer, module), p in sorted(pairs.items()):
            rank = p["A"].shape[0]
            scale = c["lora_alpha"] / (math.sqrt(rank) if c.get("use_rslora") else rank)
            self._add(layer, module, False, p["A"].T, p["B"] * scale)

    def install(self, model, config, away) -> int:
        """Attach the edits to the layers of a loaded model. `away`: decoder layers that another card holds."""
        left = {n for n in self.matrices if self.layer_of(n) not in away}
        for prefix, layer in model.named_modules():
            if getattr(layer, "quant_method", None) is None or config._base(prefix) is None:
                continue
            at, parts = 0, []
            for name in config._records(prefix):
                n = self.file.tensors[name]["shape"][0] if name in self.file.tensors else 0
                if name in left:
                    parts.append((at, at + n, *self.matrices[name]))
                    left.remove(name)
                at += n
            if parts:
                if getattr(layer, "tp_size", getattr(getattr(layer, "quant_method", None), "tp_size", 1)) != 1:
                    raise NotImplementedError("FITQ_EDIT does not support tensor-parallel layers")
                attach(layer, parts)
        if left:
            raise ValueError(f"{self.path}: {len(left)} matrices have no layer of their own in this model, e.g. {sorted(left)[:3]}")
        return sum(self.layer_of(n) not in away for n in self.matrices)


@torch.library.custom_op("fitq::low_rank", mutates_args=())
def low_rank(y: torch.Tensor, x: torch.Tensor, p: torch.Tensor, q: torch.Tensor, first: int) -> torch.Tensor:
    """y + (x @ p) @ q.T, added to the outputs from `first` on."""
    if p.shape[1] <= 16:
        return ops().low_rank(y.contiguous(), x, p, q, first)
    full = y.float()
    full[:, first : first + q.shape[0]] += (x.float() @ p) @ q.T
    return full.to(y.dtype)


@low_rank.register_fake
def _(y, x, p, q, first):
    return torch.empty_like(y)


def attach(layer, parts):
    """parts: (first output, end, reads the output?, P, Q) for each edited matrix of the layer."""
    weight = getattr(layer, "weight", None)
    if isinstance(weight, nn.Parameter) and weight.is_floating_point() and weight.dim() == 2 and weight.shape[0] >= parts[-1][1]:
        # Unquantized in memory: change the matrix itself. Free, and it also reaches models that multiply with it directly (Inkling 2).
        for a, b, on_output, p, q in parts:
            part = weight.data[a:b].float()
            p, q = p.to(part.device), q.to(part.device)
            weight.data[a:b] = (part + q @ (p.T @ part if on_output else p.T)).to(weight.dtype)
        return
    device = next(layer.parameters()).device
    for i, (_, _, _, p, q) in enumerate(parts):
        layer.register_buffer(f"fitq_edit_p{i}", p.to(device), persistent=False)
        layer.register_buffer(f"fitq_edit_q{i}", q.to(device), persistent=False)
    where = [(a, b, on_output) for a, b, on_output, _, _ in parts]
    method = copy.copy(layer.quant_method)
    plain = method.apply

    def apply(layer, x, *args, **kwargs):
        y = plain(layer, x, *args, **kwargs)
        for i, (a, b, on_output) in enumerate(where):
            y = torch.ops.fitq.low_rank(y, y[:, a:b] if on_output else x, getattr(layer, f"fitq_edit_p{i}"), getattr(layer, f"fitq_edit_q{i}"), a)
        return y

    method.apply = apply
    layer.quant_method = method
