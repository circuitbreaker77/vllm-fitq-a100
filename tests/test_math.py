"""Plugin output vs the official reference decoder (third_party/fitq), on real matrices of a model file.
Usage: python tests/test_math.py MODEL (a .fitq file or a FITQ 2.0 folder)   Needs one free GPU."""
import pathlib, sys, time
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "third_party/fitq"))
import fitq_codec, fitq2_codec
from vllm_fitq.fitqfile import FitqFile, CODES
from vllm_fitq.quant import FitqLinearMethod, fits_kernels
from torch import nn

def had(x, b):  # orthonormal Sylvester blocks on the last axis
    y = x.reshape(-1, b).clone(); h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h); y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), 2).reshape(-1, b); h *= 2
    return (y / b ** 0.5).reshape(x.shape)

def signs(words, n):
    bits = np.unpackbits(words.numpy().view(np.uint8), bitorder="little")[:n]
    return torch.from_numpy(1.0 - 2.0 * bits).double().cuda()

def reference(f, name):
    """Original-basis weight from the spec (sections 5-7): decode the ring codes with the reference codec, undo both rotations."""
    r = f.tensors[name]; N, K = r["shape"]
    if r["kind"] == "packed":
        W = CODES[r["code"]]; C = fitq_codec if f.version == 1 else fitq2_codec; ct = C.code_type_for_record(r) if f.version == 1 else C.code_type_for_record(r, 2)
        first, second = (N // 16, K // 16)[::1 if f.version == 1 else -1]
        w = f.part(name, "streams", torch.int32, (first, second, W)).numpy().view(np.uint32) if len(f.halves(name)) == 1 else f.streams(name, "cpu").contiguous().numpy().view(np.uint32).transpose(1, 0, 2)
        if f.version == 2: w = np.ascontiguousarray(w.transpose(1, 0, 2))
        q = np.concatenate([C.tiles_to_matrix(C.decode_rings(w[i:i + 16].reshape(-1, W), 256, ct), 16 * len(w[i:i + 16]), K) for i in range(0, len(w), 16)])
        q = torch.from_numpy(q.astype(np.float32)).cuda()
        t = (q - (r["centre"] if f.version == 1 else ct.centre)) * r["unit"]
    else:
        t = f.part(name, "u8", torch.uint8, (N, K)).cuda().float() - 128
    t = (t * f.part(name, "s_row", torch.float16 if f.version == 1 else torch.float32, (N,)).cuda().float()[:, None]).double()
    if r["rot_out"] > 1:
        parts = [(t, r["rot_out"])]
        if "up_rot_out" in r: parts = list(zip(t.chunk(2), (r["rot_out"], r["up_rot_out"])))  # one file has two: fitqfile.CURIOSITIES
        t = torch.cat([had(h.T, b).T for h, b in parts]) * signs(f.part(name, "out_signs", torch.int32, ((N + 31) // 32,)), N)[:, None]
    if "mask" in r["parts"]: t = t * f.part(name, "mask", torch.uint8, (N,)).cuda()[:, None]
    if r["rot_in"] > 1: t = had(t, r["rot_in"]) * signs(f.part(r["sign_in"], "bits", torch.int32, ((K + 31) // 32,)), K)
    return t.float()

def main():
    f = FitqFile(sys.argv[1]); seen = {}
    for n, r in f.tensors.items():
        if r["kind"] in ("packed", "plain8") and fits_kernels(f, n): seen.setdefault((r.get("code", "plain8"), r["rot_in"]), n)
    bad = 0; torch.manual_seed(0)
    for (code, rot), n in sorted(seen.items()):
        f.tensors[n].pop("up_rot_out", None)  # here a plain matrix; test_moe.py checks the two halves
        t0 = time.time(); W = reference(f, n); N, K = W.shape
        layer = nn.Module(); m = FitqLinearMethod(f, [n])
        with torch.device("cuda"): m.create_weights(layer, K, [N], K, N, torch.bfloat16)
        m.load(layer); res = []
        for rows in (1, 4, 16, 17, 100, 200, 700, 2048):
            x = torch.randn(rows, K, dtype=torch.bfloat16, device="cuda"); x[:, ::97] *= 6
            y = m.apply(layer, x).float(); ref = x.float() @ W.T
            res.append(((y - ref).norm() / ref.norm()).item())
        ok = all(e < 0.03 for e in res); bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {code:6s} rot_in {rot:4d} {N}x{K} rel.err " + " ".join(f"{e:.4f}" for e in res) + f"  ({time.time()-t0:.0f}s) {n}", flush=True)
        del W, layer; torch.cuda.empty_cache()
    print("FAILED" if bad else "ALL OK", len(seen)); sys.exit(bool(bad))

if __name__ == "__main__": main()
