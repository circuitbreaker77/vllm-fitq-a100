"""Edited matrices against the exact result in fp32, for few and many rows. test_edit.py MODEL FILE_OR_FOLDER

One matrix of each kind, plain and as the second of two outputs that run together. Small matrices of FITQ 2.0 files are tested in bf16, as the plugin runs them."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import torch
from torch import nn
from test_math import reference
from vllm_fitq.edits import Edit, attach
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.quant import MATRIX, SMALL, FitqLinearMethod
f = FitqFile(sys.argv[1]); e, bad, seen = Edit(sys.argv[2], f), 0, set(); torch.manual_seed(0)
class Plain:  # an unquantized matrix, like vLLM's own layers
    def apply(self, layer, x, bias=None): return x @ layer.weight.T
for name, (on_output, p, q) in sorted(e.matrices.items()):
    module = name.split(".", f.names["layers"].count(".") + 1)[-1]
    if module in seen: continue
    seen.add(module); N, K = f.tensors[name]["shape"]; packed = f.tensors[name]["kind"] in MATRIX and not (f.block and N * K <= SMALL)
    W = reference(f, name) if packed else f.plain(name, "cuda").float()
    P, Q = p.cuda(), q.cuda(); change = Q @ (P.T @ W) if on_output else Q @ P.T
    for twice in (False, True):
        def build(edited):
            layer = nn.Module(); layer.quant_method = FitqLinearMethod(f, [name] * (1 + twice)) if packed else Plain()
            if packed:
                with torch.device("cuda"): layer.quant_method.create_weights(layer, K, [N] * (1 + twice), K, N * (1 + twice), torch.bfloat16)
                layer.quant_method.load(layer)
            else: layer.weight = nn.Parameter(torch.cat([W] * (1 + twice)).bfloat16(), requires_grad=False)
            if edited: attach(layer, [(N * twice, N * (1 + twice), on_output, p, q)])
            return layer
        edited, plain = build(True), build(False)
        for rows in (1, 6, 700):
            x = torch.randn(rows, K, device="cuda").bfloat16(); y, before = (l.quant_method.apply(l, x).float() for l in (edited, plain))
            want = torch.cat([before[:, :N * twice], x.float() @ (W + change).T], -1); raw = before[:, -N:] - x.float() @ W.T
            err, limit = ((y - want)[:, -N:].norm() / want[:, -N:].norm()).item(), (raw.norm() / want[:, -N:].norm()).item()
            moved = ((y[:, -N:] - before[:, -N:]).norm() / (x.float() @ change.T).norm()).item()  # size of the change against the exact one
            rest = torch.equal(y[:, :-N], before[:, :-N]); print_as = "FITQ" if packed else "bf16"; ok = err < 1.2 * limit + 4e-3 and abs(moved - 1) < 0.05 and rest; bad += not ok
            print("ok " if ok else "BAD", name, print_as, "second of two" if twice else "", f"{rows} rows: error {err:.4f} (unedited {limit:.4f}), size of the change {moved:.3f}")
print("FAILED" if bad else f"ALL OK, {len(e.matrices)} matrices in the edit"); sys.exit(bool(bad))
