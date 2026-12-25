"""Fused expert kernel vs the reference decoder: random inputs and routing, all activations, padding tokens. Usage: python tests/test_moe.py MODEL.fitq [layers...]"""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import torch
from types import SimpleNamespace as NS
from torch import nn
from test_math import reference
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.quant import FitqMoEMethod
f = FitqFile(sys.argv[1]); bad = 0; torch.manual_seed(0); TOPK = 8
def gate(kind, a, b, g, u):  # reference for all activations
    if kind == "relu2_tanh": return (b * torch.tanh(g / b)).clamp(min=0) ** 2
    if kind == "gelu_tanh": return nn.functional.gelu(g, approximate="tanh") * u
    if kind == "silu_clamp": g, u = g.clamp(max=a), u.clamp(-b, b)
    sig = torch.sigmoid(g)
    if kind == "silu_softcap": g, u = a * torch.tanh(g / a), b * torch.tanh(u / b)
    return g * sig * u
bases = [f"{f.names['layers']}{l}.{f.names['experts']}" for l in (sys.argv[2:] or ["0", "20", "39"])]
bases += [b for b in ("mtp.layers.0.mlp.experts",) if f"{b}.0.gate_up" in f.tensors]
for base in bases:
    t0 = time.time(); E = sum(1 for n in f.tensors if n.startswith(base + ".") and n.endswith(".down")); D = f.tensors[f"{base}.0.down"]["shape"][0]; I = max(f.tensors[f"{base}.{e}.down"]["shape"][1] for e in range(E))
    gated = f.tensors[f"{base}.0.gate_up"]["shape"][0] == 2 * f.tensors[f"{base}.0.down"]["shape"][1]  # else the experts have only an up matrix
    moe = NS(moe_parallel_config=NS(tp_size=1, ep_size=1), has_bias=False, activation=NS(value="silu" if gated else "clamped_relu2_no_mul"), swiglu_limit=None, activation_clamped_relu2_limit=16., num_experts=E)
    layer = nn.Module(); layer.apply_router_weight_on_input = False; m = FitqMoEMethod(f, base, moe)
    with torch.device("cuda"): m.create_weights(layer, E, D, I, torch.bfloat16)
    m.load(layer); use = 24  # reference decoding is slow: route to a subset of experts
    pick = torch.randperm(E)[:use]; W = {int(e): (reference(f, f"{base}.{e}.gate_up"), reference(f, f"{base}.{e}.down")) for e in pick}; res = []
    others = (("silu_clamp", .5, .4), ("silu_softcap", .5, .4), ("silu_softcap", 4., 25.), ("gelu_tanh", 0., 0.)) if gated else (("relu2_tanh", 0., .3), ("relu2_tanh", 0., 2.))
    for rows, m.act in [(r, m.act) for r in (1, 4, 9, 64, 700)] + [(r, k) for k in others for r in (3, 700)]:
        x = torch.randn(rows, D, dtype=torch.bfloat16, device="cuda")
        ids = torch.stack([pick[torch.randperm(use)[:TOPK]] for _ in range(rows)]).int().cuda(); w = torch.rand(rows, TOPK, device="cuda").softmax(-1)
        y = m.apply(layer, x, w, ids, None, None).float(); ref = torch.zeros(rows, D, device="cuda")
        for e, (gu, dn) in W.items():
            r, c = (ids == e).nonzero(as_tuple=True)
            if len(r):
                h = x[r].float() @ gu.T; I = dn.shape[1]; ref.index_add_(0, r, (gate(*m.act, h[:, :I], h[:, I:]) @ dn.T) * w[r, c, None])
        res.append(((y - ref).norm() / ref.norm()).item())
    # Padding tokens: every id -1 and the weights unset. They must come out as 0 and leave the other rows alone.
    hole = torch.arange(rows, device="cuda") % 3 == 1; y0 = m.apply(layer, x, w, ids, None, None)
    y1 = m.apply(layer, x, w.masked_fill(hole[:, None], float("nan")), ids.masked_fill(hole[:, None], -1), None, None)
    if y1[hole].any() or (y1[~hole].float() - y0[~hole].float()).norm() > 1e-3 * y0[~hole].float().norm(): res.append(float("inf"))
    ok = all(e < 0.05 for e in res); bad += not ok; print("ok " if ok else "BAD", base, f"E={E} rel.err", " ".join(f"{e:.4f}" for e in res), f"({time.time()-t0:.0f}s)", flush=True)
print("FAILED" if bad else "ALL OK"); sys.exit(bool(bad))
