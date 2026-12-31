"""FITQ 2.0's arithmetic step by step (FORMAT.md 2.0, sections 2.2 and 4: rotate, one int8 scale per 128 inputs, exact integer sums) against the kernels.
Unlike test_math.py, which allows for the error of int8 activations, this must agree up to rounding to bf16.
Usage: python tests/test_blocks.py FOLDER   A model, or vectors_v2/e2e_256x512 of github.com/Morrowmake/fitq, which has all codes."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import torch
from torch import nn
from test_math import had, signs
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.quant import FitqLinearMethod, fits_kernels
from vllm_fitq.unpack import SPEC, decode_tiles

f = FitqFile(sys.argv[1]); seen, bad = {}, 0; torch.manual_seed(0)
for n, r in f.tensors.items():
    if r["kind"] in ("packed", "plain8") and fits_kernels(f, n): seen.setdefault((r.get("code", "plain8"), r["rot_in"], r["rot_out"], "mask" in r["parts"]), n)
for (code, rot_in, rot_out, masked), name in sorted(seen.items()):
    r = f.tensors[name]; N, K = r["shape"]; N0 = min(N, 8192)
    if r["kind"] == "packed":
        t = f.streams(name, "cuda")[: N0 // 16]; q = torch.cat([decode_tiles(c.flatten(0, 1), code).view(len(c), K // 16, 16, 16).transpose(1, 2).reshape(-1, K) for c in t.split(32)])
        centre, unit = SPEC[code][7] / 256, r["unit"]
    else: q, centre, unit = f.part(name, "u8", torch.uint8, (N, K))[:N0].cuda().float(), 128., 1.
    q = q.double(); s_row = f.s_row(name)[:N0].cuda().double(); s_in = signs(f.part(r["sign_in"], "bits", torch.int32, ((K + 31) // 32,)), K)
    layer = nn.Module(); m = FitqLinearMethod(f, [name])
    with torch.device("cuda"): m.create_weights(layer, K, [N], K, N, torch.bfloat16)
    m.load(layer); res, mean = [], []
    for rows in (1, 2, 7, 8, 9, 16, 17, 64, 100, 300, 2048):
        x = torch.randn(rows, K, dtype=torch.bfloat16, device="cuda") * torch.rand(rows, K // 128, device="cuda").mul(8).exp().bfloat16().repeat_interleave(128, 1)  # blocks of very different size
        if rows == 9: x[3] = 0; x[4, 128:256] = 0
        a = had(x.double() * s_in, rot_in).float().view(rows, -1, 128); peak = a.abs().amax(-1).clamp(min=1e-8)
        a = (a * (127.0 / peak)[..., None]).round().clamp(-127, 127).double(); scale = (peak / 127.0).double()
        dot = torch.einsum("rbk,nbk->rnb", a, q.view(N0, -1, 128)); y = ((dot - centre * a.sum(-1)[:, None]) * scale[:, None]).sum(-1) * unit * s_row
        if rot_out > 1: y = had(y, rot_out) * signs(f.part(name, "out_signs", torch.int32, ((N + 31) // 32,)), N)[:N0]
        if "mask" in r["parts"]: y = y * f.part(name, "mask", torch.uint8, (N,))[:N0].cuda()
        z = m.apply(layer, x)[:, :N0].double(); e = (z - y).norm(dim=1) / y.norm(dim=1).clamp(min=1e-6); res.append(e.max().item()); mean.append(e.mean().item())
    # Rounding to bf16 gives 0.0017. An input that falls between two int8 steps may round the other way here than in the kernel: 0.002 more for that row.
    ok = all(e < 6e-3 for e in res) and all(e < 2.2e-3 for e in mean); bad += not ok
    print("ok " if ok else "BAD", f"{code:7s} rot {rot_in}/{rot_out} {N}x{K}{' masked' if masked else ''} rel.err", " ".join(f"{e:.4f}" for e in res), f"mean {max(mean):.4f}", name, flush=True)
    del q, layer
print("FAILED" if bad else "ALL OK", len(seen)); sys.exit(bool(bad))
