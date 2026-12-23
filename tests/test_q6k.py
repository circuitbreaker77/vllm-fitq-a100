"""Rows of a Q6_K table read from the SSD vs llama.cpp's decoder. Usage: test_q6k.py TABLE.gguf GGUF_PY_DIR"""
import pathlib, sys, time
sys.path[:0] = [sys.argv[2], str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np, torch
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from vllm_fitq.q6k_table import Q6KTable, gguf_tensors
path = sys.argv[1]; ref = GGUFReader(path).tensors[0]; mine = gguf_tensors(path)
assert mine == {ref.name: ([int(v) for v in ref.shape], int(ref.tensor_type), int(ref.data_offset))}, (mine, ref); print("ok  header", mine)
total = int(ref.shape[1]); first = 384006168; bad = 0  # DeepSeek V4.1 Flash: layer 1's rows, then layer 14's
raw = np.memmap(path, np.uint8, "r", int(ref.data_offset), (total, 210)); rng = torch.Generator().manual_seed(1)
for a, n in ((0, first), (first, total - first)):
    t = Q6KTable(path, a, n, 2048 * 24); ids = torch.randint(0, n, (2048, 24), generator=rng); ids[0, :4] = torch.tensor([0, 1, n - 1, n - 2]); ids[1] = ids[0]
    out = torch.empty(2048, 24, 256, device="cuda"); t.lookup(ids.int().cuda(), out)
    want = torch.from_numpy(dequantize(np.asarray(raw[a + ids[:200].reshape(-1).numpy()]), GGMLQuantizationType.Q6_K).copy()).view(200, 24, 256)
    worst = (out[:200].cpu() - want).abs().max().item(); ok = worst < 1e-6 and want.abs().max() > 0; bad += not ok
    print("ok " if ok else "BAD", f"rows {a}..{a + n}: largest difference {worst:.1e}, values up to {want.abs().max():.3f}")
    bf = torch.empty(2048, 24, 256, dtype=torch.bfloat16, device="cuda")
    for tokens in (1, 8, 64, 512, 2048):  # fresh random rows: almost never in the page cache
        r = []
        for _ in range(9):
            i = torch.randint(0, n, (tokens, 24), generator=rng).int().cuda(); torch.cuda.synchronize(); s = time.perf_counter(); t.lookup(i, bf[:tokens]); torch.cuda.synchronize(); r.append(time.perf_counter() - s)
        r.sort(); print(f"    {tokens:5} tokens: {r[4] * 1e3:7.2f} ms (worst {r[-1] * 1e3:.2f}), {tokens / r[4]:,.0f} tokens/s for one table")
    i = torch.randint(0, n, (4, 24), generator=rng); a0 = bf[:4].clone(); t.lookup(i.int().cuda(), a0); i[1:3, 5:] = -1; b0 = torch.full_like(a0, 7); t.lookup(i.int().cuda(), b0)
    live = (i >= 0).cuda(); ok = not b0[~live].any() and torch.equal(a0[live], b0[live]); bad += not ok; print("ok " if ok else "BAD", "rows marked -1 are zero, the others unchanged")
    # Recorded in a CUDA graph: every replay must read the rows of the ids it finds, not those of the recording.
    gi = torch.zeros(6, 24, dtype=torch.int32, device="cuda"); go = torch.empty(6, 24, 256, dtype=torch.bfloat16, device="cuda"); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): t.lookup(gi, go)
    ok = True
    for _ in range(20):
        i = torch.randint(-1, n, (6, 24), generator=rng).int().cuda(); gi.copy_(i); g.replay(); e = torch.empty_like(go); got = go.clone(); t.lookup(i, e); ok &= torch.equal(got, e)
    bad += not ok; print("ok " if ok else "BAD", "20 graph replays with new ids"); del g
print("FAILED" if bad else "ALL OK"); sys.exit(bool(bad))
