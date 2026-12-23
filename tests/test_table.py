"""Int8 n-gram table vs decoding the same rows from the file. Usage: python tests/test_table.py QWEN4.fitq"""
import sys, torch
from types import SimpleNamespace as NS
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.qwen4_table import FitqRowTable
f = FitqFile(sys.argv[1]); b = next(n for n in f.tensors if n.endswith("shard_0.weight")).removesuffix("0.weight")
names = [f"{b}{i}.weight" for i in range(2)]; R, d = f.tensors[names[0]]["shape"]
l = NS(weight=torch.nn.Parameter(torch.empty(2 * R + 5, d, dtype=torch.uint8, device="cuda"), False), weight_scale=torch.nn.Parameter(torch.empty(2 * R + 5, 1, dtype=torch.float16, device="cuda"), False), params_dtype=torch.bfloat16)
m = FitqRowTable(f, names); m.load(l); ids = torch.randint(0, 2 * R, (300, 16), device="cuda")
ref = torch.cat([f.plain(n, "cuda") for n in names])[ids]; pad = m.embedding(l, torch.tensor([2 * R + 1], device="cuda"))
print("identical" if torch.equal(m.embedding(l, ids), ref) and not pad.any() else "DIFFERENT")
