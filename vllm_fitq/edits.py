"""Published low-rank weight edits, applied while the model runs: FITQ_EDIT=edit.safetensors.

An edit changes the output matrices W of some layers to W' = W - s * B * B^T * W. B [hidden, k] holds k orthonormal directions, s is a
strength per matrix. Since y = W x, that is y' = y - s * B * (B^T y): it needs the output only, so it works on any quantization of W.

Tensors: `basis.layer{N}` and `strength.layer{N}.{module}`, with the module names of the original checkpoint, e.g. attn.wo_b."""
import os
import re

import torch
from safetensors import safe_open
from torch import nn

from .quant import FitqLinearMethod


class Edit:
    def __init__(self, path: str):
        self.path, self.layers = path, {}
        with safe_open(path, "pt") as f:
            names = set(f.keys())
            for name in sorted(names):
                m = re.fullmatch(r"strength\.layer(\d+)\.(.+)", name)
                if m is None:
                    if not re.fullmatch(r"basis\.layer\d+", name):
                        raise ValueError(f"{path}: unknown entry {name}")
                    continue
                basis = f.get_tensor(f"basis.layer{m[1]}").float()
                if (basis.T @ basis - torch.eye(basis.shape[1])).abs().max() > 1e-4:
                    raise ValueError(f"{path}: the directions of layer {m[1]} are not orthonormal")
                self.layers[int(m[1]), m[2]] = basis, float(f.get_tensor(name))
        if not self.layers:
            raise ValueError(f"{path}: no edits found")

    @staticmethod
    def from_environment() -> "Edit | None":
        path = os.environ.get("FITQ_EDIT")
        return Edit(path) if path else None

    def find(self, records: list[str], start: str):
        """(basis, strength) for the layer that holds these records, or None. `start`: the file's prefix of layer names."""
        found = [self.layers[key] for r in records if (m := re.fullmatch(re.escape(start) + r"(\d+)\.(.+)\.weight", r)) and (key := (int(m[1]), m[2])) in self.layers]
        if found and len(records) != 1:
            raise NotImplementedError(f"an edit of matrices that run together: {records}")
        return found[0] if found else None


class EditedLinearMethod(FitqLinearMethod):
    def __init__(self, file, names, basis, strength):
        super().__init__(file, names)
        self.basis, self.strength = basis, strength

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        layer.fitq_edit = nn.Parameter(torch.empty(self.basis.shape, dtype=torch.float32), requires_grad=False)
        if self.basis.shape[0] != self.args[-1]:
            raise ValueError(f"{self.names}: {self.args[-1]} outputs, the edit has {self.basis.shape[0]}")

    def load(self, layer):
        super().load(layer)
        layer.fitq_edit.data.copy_(self.basis)

    def apply(self, layer, x, bias=None):
        y = super().apply(layer, x)
        full = y.float()
        full = full - (full @ layer.fitq_edit * self.strength) @ layer.fitq_edit.T
        y = full.to(y.dtype)
        return y if bias is None else y + bias
