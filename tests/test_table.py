"""The n-gram table on the card and on the SSD vs decoding the same rows from the file. Usage: python tests/test_table.py QWEN4 (.fitq file or FITQ 2.0 folder)"""
import sys, torch
from types import SimpleNamespace as NS
from vllm_fitq.fitqfile import FitqFile
from vllm_fitq.qwen4_table import FitqDiskTable, FitqInt8DiskTable, FitqRowTable
f = FitqFile(sys.argv[1]); b = next(n for n in f.tensors if n.endswith("shard_0.weight")).removesuffix("0.weight")
names = [f"{b}{i}.weight" for i in range(2)]; R, d = f.tensors[names[0]]["shape"]
m = FitqRowTable(f, names); kind = torch.uint8 if m.int8 else torch.bfloat16
l = NS(weight=torch.nn.Parameter(torch.empty(2 * R + 5, d, dtype=kind, device="cuda"), False), weight_scale=torch.nn.Parameter(torch.empty(2 * R + 5, 1, dtype=torch.float16, device="cuda"), False), params_dtype=torch.bfloat16)
m.load(l); ids = torch.randint(0, 2 * R, (300, 16), device="cuda")
ref = torch.cat([f.plain(n, "cuda") for n in names])[ids]; pad = m.embedding(l, torch.tensor([2 * R + 1], device="cuda"))
card = torch.equal(m.embedding(l, ids), ref) and not pad.any()
# The SSD table without vLLM's constructor, which needs a running engine: only what bind(), copy_ids_to_host(), stage_rows() and staged_rows() use.
t = FitqInt8DiskTable.__new__(FitqInt8DiskTable) if m.int8 else FitqDiskTable.__new__(FitqDiskTable); torch.nn.Module.__init__(t)
rows = (512, 16); t._pin_memory, t._nvfp4, t.org_vocab_size, t.params_dtype = True, False, 2 * R, torch.bfloat16
t._host_ids = torch.empty(rows, dtype=torch.long, pin_memory=True); t.weight_scale = l.weight_scale
t._planes = {"weight": (torch.zeros((*rows, d), dtype=kind, device="cuda"), torch.empty((*rows, d), dtype=kind, pin_memory=True))}
t._distinct_rows = {"weight": torch.empty((rows[0] * rows[1], d * kind.itemsize), dtype=torch.uint8)}
t.bind(f, names); t.copy_ids_to_host(ids); torch.cuda.synchronize(); t.stage_rows(300)
ssd = torch.equal(t.staged_rows(300), ref.flatten(-2))
print("int8" if m.int8 else "bf16", "card", "identical" if card else "DIFFERENT", "ssd", "identical" if ssd else "DIFFERENT"); sys.exit(not (card and ssd))
