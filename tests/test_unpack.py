"""Unpacked matrices vs the reference decoder. Usage: test_unpack.py MODEL.fitq"""
import pathlib, sys, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_math import reference
from vllm_fitq.fitqfile import FitqFile
f = FitqFile(sys.argv[1]); seen = {}
for n, r in f.tensors.items():
    if r["kind"] in ("packed", "plain8") and ".experts." not in n: seen.setdefault((r.get("code", "plain8"), r["rot_in"], r["rot_out"]), n)
worst = max(((f.plain(n, "cuda", torch.float32) - (w := reference(f, n))).norm() / w.norm()).item() for n in seen.values()) if seen else 0.0  # some files have only experts in FITQ
print("ok" if worst < 1e-4 else "BAD", len(seen), "kinds, worst difference", worst)
