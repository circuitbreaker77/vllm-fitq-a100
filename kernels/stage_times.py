"""Expert layer: time per stage, for one build of the kernels. stage_times.py LIB.so MODEL.fitq LAYER ROWS... (run two builds in turn on the same card)"""
import collections, pathlib, sys, time
import torch
from types import SimpleNamespace as NS
from torch import nn
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vllm_fitq import quant
from vllm_fitq.fitqfile import FitqFile
torch.ops.load_library(sys.argv[1]); quant.ops = lambda: torch.ops._fitqk
f = FitqFile(sys.argv[2]); base = f"{f.names['layers']}{sys.argv[3]}.{f.names['experts']}"; torch.manual_seed(0)
E = sum(1 for n in f.tensors if n.startswith(base + ".") and n.endswith(".down")); D, I = f.tensors[f"{base}.0.down"]["shape"]; K = f.meta.get("experts_per_token") or 8
layer = nn.Module(); layer.apply_router_weight_on_input = False
m = quant.FitqMoEMethod(f, base, NS(moe_parallel_config=NS(tp_size=1, ep_size=1), has_bias=False, activation=NS(value="silu"), swiglu_limit=10.0, num_experts=E))
with torch.device("cuda"): m.create_weights(layer, E, D, I, torch.bfloat16)
m.load(layer)
for rows in map(int, sys.argv[4:]):
    sets = [(torch.randn(rows, D, dtype=torch.bfloat16, device="cuda"), torch.rand(rows, K, device="cuda").softmax(-1), torch.rand(rows, E, device="cuda").topk(K).indices.int()) for _ in range(16)]
    go = lambda n: [m.apply(layer, *sets[i % 16], None, None) for i in range(n)]
    n = 400 if rows <= 64 else 60; go(50); torch.cuda.synchronize(); t = time.perf_counter(); go(n); torch.cuda.synchronize(); total = (time.perf_counter() - t) / n * 1e6
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p: go(32); torch.cuda.synchronize()
    d = collections.OrderedDict()
    for e in sorted((e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA), key=lambda e: e.time_range.start):
        k = e.name.split("(")[0].split("<")[0].split("::")[-1]; d[k] = d.get(k, 0) + e.device_time / 32
    print(f"{pathlib.Path(sys.argv[1]).stem} L{sys.argv[3]} top{K} rows {rows:4}: {total:7.1f} us |", " ".join(f"{k} {v:.1f}" for k, v in d.items()), flush=True)
