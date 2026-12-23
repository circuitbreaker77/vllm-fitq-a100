"""An edited matrix against W - s B B^T W in fp32, for few and many rows. test_edit.py MODEL.fitq EDIT.safetensors"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import torch
from torch import nn
from test_math import reference
from vllm_fitq.edits import Edit, EditedLinearMethod
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.quant import FitqLinearMethod
f, e, bad = FitqFile(sys.argv[1]), Edit(sys.argv[2]), 0; torch.manual_seed(0); seen = set()
for (n, module), (basis, s) in sorted(e.layers.items(), key=lambda x: -x[1][1]):
    if module in seen: continue
    seen.add(module); name = f"{f.names['layers']}{n}.{module}.weight"; N, K = f.tensors[name]["shape"]
    assert e.find([name], f.names["layers"])[1] == s
    W, B = reference(f, name), basis.cuda(); want = W - s * B @ (B.T @ W); out = []
    for m in (EditedLinearMethod(f, [name], basis, s), FitqLinearMethod(f, [name])):
        layer = nn.Module()
        with torch.device("cuda"): m.create_weights(layer, K, [N], K, N, torch.bfloat16)
        m.load(layer); out.append((m, layer))
    for rows in (1, 6, 700):
        x = torch.randn(rows, K, device="cuda").bfloat16(); y, plain = (m.apply(l, x).float() for m, l in out); ref = x.float() @ want.T; raw = x.float() @ W.T
        err, before = ((y - ref).norm() / ref.norm()).item(), ((plain - raw).norm() / raw.norm()).item()
        within = ((y @ B - ref @ B).norm() / (raw @ B).norm()).item()  # along the directions, relative to the unedited output there
        ok = err < 1.2 * before + 1e-3 and within < 0.05; bad += not ok
        print("ok " if ok else "BAD", name, f"strength {s:.2f}, {rows} rows: error {err:.4f} (unedited {before:.4f}), along the directions {within:.4f}")
print("FAILED" if bad else "ALL OK"); sys.exit(bool(bad))
