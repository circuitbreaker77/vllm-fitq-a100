"""GLM-5.3-Flash's A100 parts against plain PyTorch: keys of token groups, selection, sparse attention. Needs one GPU, no model."""
import sys
from types import SimpleNamespace as NS

import torch
from vllm_fitq import glm5next as g
from vllm_fitq.quant import ops
from vllm_fitq.sparse_mla import attend

torch.manual_seed(0)
dev, bad, F8, POOL, PAGE = "cuda", 0, torch.float8_e4m3fn, 4, 64


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", name, note, flush=True)


H = torch.ones(1, 1, dtype=torch.float64, device=dev)
for _ in range(7):
    H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)])


def reference(x):  # rotate, round to bf16, FP8 with a power-of-two scale
    v = (x.double() @ H / 128**0.5).float().bfloat16().float()
    m, e = torch.frexp(v.abs().amax(-1, keepdim=True).clamp(min=g.FLOOR).double() / 448)
    s = torch.ldexp(torch.ones_like(m), torch.where(m == 0.5, e - 1, e)).float()
    return (v / s).clamp(-448, 448).to(F8).float(), s


for size in (1e-6, 1.0, 200.0):
    q = (torch.randn(40000, 128, device=dev) * size).bfloat16()
    got, s = ops().fp8_rotated(q, g.FLOOR)
    want, ws = reference(q)
    off = (got.view(F8).float() != want).float().mean().item()
    check(f"queries x{size}", torch.equal(s, ws) and off < 2e-3, f"codes differing {off:.1e}")

# Three requests of different lengths, fed in steps that cut anywhere: single tokens, a few, long pieces.
bias = torch.randn(POOL, 128, device=dev)
for ring in (4, 8, 16):
    LENS = [3, 830, 2571]
    k = [torch.randn(n, 128, device=dev).bfloat16() for n in LENS]
    gate = [(3 * torch.randn(n, 128, device=dev)).bfloat16() for n in LENS]
    cache = torch.zeros(40, PAGE, 132, dtype=torch.uint8, device=dev)
    rings = torch.full((9, 2, ring, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    order, home, done = torch.randperm(39, device=dev) + 1, [5, 2, 7], [0, 0, 0]
    pages = [order[:1], order[1:5], order[5:16]]
    while any(d < n for d, n in zip(done, LENS)):
        ks, gs, slots, rs = [], [], [], []
        for r in range(3):
            step = min(LENS[r] - done[r], int(torch.tensor([0, 1, 1, 2, 3, 5, 6, 13, 64, 301])[torch.randint(10, ())]))
            at = torch.arange(done[r], done[r] + step, device=dev)
            grp = at // POOL
            ks.append(k[r][at]), gs.append(gate[r][at])
            slots.append(torch.where(at % POOL == POOL - 1, pages[r][(grp // PAGE).clamp(max=len(pages[r]) - 1)] * PAGE + grp % PAGE, -1))
            rs.append(home[r] * ring + at % ring)
            done[r] += step
        pad = torch.randn(3, 128, device=dev).bfloat16()  # recorded graphs round the batch up
        ops().fp8_pooled_keys(torch.cat(ks + [pad]), torch.cat(gs + [pad]), bias, torch.cat(slots), torch.cat(rs), cache, rings, g.FLOOR)
    off = 0
    same = True
    for r, n in enumerate(LENS):
        full = n // POOL
        if not full:
            continue
        kk, ss = k[r][: full * POOL].view(full, POOL, 128).float(), gate[r][: full * POOL].view(full, POOL, 128).float() + bias
        want, ws = reference((kk * torch.softmax(ss, 1)).sum(1).bfloat16().float())
        at = torch.arange(full, device=dev)
        flat, page = cache.reshape(40, -1), pages[r][at // PAGE]
        got = flat[:, : PAGE * 128].reshape(40, PAGE, 128)[page, at % PAGE].contiguous().view(F8).float()
        gs_ = flat[:, PAGE * 128 :].contiguous().view(torch.float32)[page, at % PAGE]
        fit = gs_ == ws[:, 0]
        same &= fit.float().mean().item() > 0.99
        off = max(off, (got[fit] != want[fit]).float().mean().item())
    check(f"group keys, ring of {ring}", same and off < 1e-2, f"codes differing {off:.1e}")
    whole = torch.zeros_like(cache)
    fresh = torch.full_like(rings, float("nan"))
    for r, n in enumerate(LENS):  # each request in one step: must give the same bytes
        at = torch.arange(n, device=dev)
        slot = torch.where(at % POOL == POOL - 1, pages[r][(at // POOL // PAGE).clamp(max=len(pages[r]) - 1)] * PAGE + at // POOL % PAGE, -1)
        ops().fp8_pooled_keys(k[r], gate[r], bias, slot, home[r] * ring + at % ring, whole, fresh, g.FLOOR)
    check(f"  the same from whole prompts", torch.equal(whole, cache) and torch.equal(fresh[home[1:]], rings[home[1:]]))

# Selection: for every token the 512 best of the groups completed up to and including it, then the tokens after the last complete group.
HEADS, GROUPS = 32, 512
n = 9001
key = torch.randn(n // POOL, 128, device=dev).bfloat16()
codes, scale = ops().fp8_rotated(key, g.FLOOR)
pages = torch.randperm(45, device=dev)[: -(-len(key) // PAGE)].int()
cache = torch.zeros(45, PAGE, 132, dtype=torch.uint8, device=dev)
flat, at = cache.view(45, -1), torch.arange(len(key), device=dev)
flat[:, : PAGE * 128].view(45, PAGE, 128)[pages[at // PAGE].long(), at % PAGE] = codes
flat[:, PAGE * 128 :].contiguous()
scales = torch.zeros(45, PAGE, device=dev)
scales[pages[at // PAGE].long(), at % PAGE] = scale[:, 0]
flat[:, PAGE * 128 :] = scales.view(torch.uint8)
q, qs = ops().fp8_rotated(torch.randn(n * HEADS, 128, device=dev).bfloat16(), g.FLOOR)
q, w = q.view(n, HEADS, 128), torch.randn(n, HEADS, device=dev) * qs.view(n, HEADS) * 0.01
kd, qd = codes.view(F8).double() * scale, q.view(F8).double()


def compare(name, out, tokens):
    worst, ok = 0.0, True
    for row, t in zip(out, tokens):
        full = (t + 1) // POOL
        kept = row[row >= 0].long()
        want = min(full, GROUPS) * POOL + (t + 1) % POOL
        tail = kept[len(kept) - (t + 1) % POOL :]
        ok &= len(kept) == want == len(kept.unique()) and bool((row[:want] >= 0).all()) and tail.tolist() == list(range(full * POOL, t + 1))
        if full > GROUPS and ok:
            e = (torch.relu(qd[t] @ kd[:full].T) * w[t].double()[:, None]).sum(0)
            chosen = kept[: GROUPS * POOL].view(-1, POOL)
            ok &= bool((chosen == chosen[:, :1] // POOL * POOL + torch.arange(POOL, device=dev)).all())
            worst = max(worst, ((e.topk(GROUPS).values.sum() - e[chosen[:, 0] // POOL].sum()) / e.abs().sum()).item())
    check(name, ok and worst < 1e-6, f"loss of selected score {worst:.1e}")


tokens = [0, 2, 3, 4, 2047, 2048, 2050, 2051, 5000, 9000]
pos = torch.tensor(tokens, device=dev)
table = torch.zeros(len(tokens), 128, dtype=torch.int32, device=dev)
table[:, : len(pages)] = pages
decode = NS(seq_lens=((pos + 1) // POOL).int()[:, None], block_table=table)
out = torch.full((len(tokens), 2176), -1, dtype=torch.int32, device=dev)
g.select(out, pos, POOL, GROUPS, n, lambda o: g.writing_topk(decode, cache, q[pos], w[pos], o, 8192))
compare("selection, writing", out, tokens)
chunk = NS(local_total_seq_lens=len(key), max_local_total_seq_lens=len(key), token_start=0, token_end=n, skip_kv_gather=False, block_table=pages[None],
           local_cu_seq_lens=torch.tensor([0, len(key)], dtype=torch.int32, device=dev), cu_seqlen_ks=torch.zeros(n, dtype=torch.int32, device=dev),
           cu_seqlen_ke=(torch.arange(1, n + 1, device=dev) // POOL).int())
out = torch.full((n, 2176), -1, dtype=torch.int32, device=dev)
g.select(out, torch.arange(n, device=dev), POOL, GROUPS, n, lambda o: g.prompt_topk([chunk], cache, q, w, o, HEADS))
compare("selection, prompt", out[pos], tokens)

for count in (1, 9, 64, 200):
    rows = torch.randn(6000, 512, device=dev).bfloat16()
    q = torch.randn(count, 64, 512, device=dev).bfloat16()
    index = torch.stack([torch.randperm(6000, device=dev)[:2176] for _ in range(count)]).int()
    counts = torch.randint(1, 2177, (count,), device=dev).int()
    counts[-1] = 0 if count > 1 else 2176
    index[torch.arange(2176, device=dev)[None] >= counts[:, None]] = -1
    got, worst = attend(q, rows, index, counts, 1 / 16), 0.0
    for t in range(0, count, 7):
        use = index[t, : counts[t]].long()
        want = torch.softmax(q[t].double() @ rows[use].double().T / 16, -1) @ rows[use].double() if len(use) else torch.zeros(64, 512, device=dev)
        worst = max(worst, ((got[t].double() - want).norm() / want.norm().clamp(min=1e-9)).item())
    few = counts.clamp(max=700)
    wide = torch.stack((few, few + 1), 1)[:, 0]  # not contiguous either
    check(f"attention, {count} tokens, part of a wider list", torch.equal(attend(q, rows, index[:, :700], wide, 1 / 16), attend(q, rows, index[:, :700].contiguous(), few, 1 / 16)))
    check(f"attention, {count} tokens", worst < 4e-3 and not (count > 1 and got[-1].any()), f"error {worst:.1e}")

# A cache with other layers' memory between its rows, and one that is not aligned to 16 bytes: the same result
q, index = torch.randn(100, 64, 512, device=dev).bfloat16(), torch.randint(0, 900, (100, 300), device=dev).int()
rows, counts = torch.randn(900, 512, device=dev).bfloat16(), torch.randint(0, 301, (100,), device=dev).int()
wide, odd = torch.zeros(900, 1536, device=dev).bfloat16(), torch.zeros(900 * 512 + 1, device=dev).bfloat16()
wide[:, 512:1024], odd[1:] = rows, rows.view(-1)
plain = attend(q, rows, index, counts, 1 / 16)
check("attention, rows with gaps", torch.equal(plain, attend(q, wide[:, 512:1024], index, counts, 1 / 16)))
check("attention, unaligned rows", (plain.float() - attend(q, odd[1:].view(900, 512), index, counts, 1 / 16).float()).norm() < 3e-3 * plain.float().norm())

# Hy4 Flash writes its keys in PyTorch, with a fixed number of places per step. Unused places must leave the cache as it is: page 0 can be memory of other layers.
from vllm_fitq import hy4flash as h

# Hy4 Flash attention: sinks, rotary dimensions next to the latent ones (the first 512 numbers of a row are the value), unused places (-1) anywhere, tokens without rows
for count, heads in ((1, 64), (5, 64), (40, 32), (63, 64), (64, 64), (150, 64), (150, 32)):  # from 64 tokens on another kernel
    rows = torch.randn(3000, 576, device=dev).bfloat16()
    q = torch.randn(count, heads, 576, device=dev).bfloat16()
    sinks = torch.randn(heads, device=dev)
    index = torch.stack([torch.randperm(3000, device=dev)[:2048] for _ in range(count)]).int()
    used = torch.rand(count, 2048, device=dev) < torch.rand(count, 1, device=dev)  # counts from 0 to the width, in any places
    used[0] = False if count > 1 else True  # token 0 has no row at all (unless it is the only one)
    index[~used] = -1
    got, worst = h.attend(q, rows, index, 1 / 16, sinks, 512), 0.0
    for t in range(count):
        use = index[t][index[t] >= 0].long()
        logit = torch.cat((q[t].double() @ rows[use].double().T / 16, sinks.double()[:, None]), -1)
        want = torch.softmax(logit, -1)[:, :-1] @ rows[use, :512].double()
        worst = max(worst, ((got[t].double() - want).norm() / want.norm().clamp(min=1e-9)).item())
    check(f"Hy4 attention, {count} tokens, {heads} heads", worst < 4e-3, f"error {worst:.1e}")
    # Prompts shorter than the list pass a slice of it, whose rows are not next to each other in memory.
    check(f"Hy4 attention, {count} tokens, {heads} heads, part of a wider list", torch.equal(h.attend(q, rows, index[:, :700], 1 / 16, sinks, 512), h.attend(q, rows, index[:, :700].contiguous(), 1 / 16, sinks, 512)))

cache = torch.randint(0, 256, (6, PAGE, 132), dtype=torch.uint8, device=dev)
before, code, scale = cache.clone(), torch.randint(0, 256, (4, 128), dtype=torch.uint8, device=dev), torch.rand(4, 1, device=dev)
page, row, live = torch.tensor([3, 5, 2, 0], device=dev), torch.tensor([7, 63, 1, 9], device=dev), torch.tensor([True, True, False, True], device=dev)
h.store_keys(cache, code, scale, page, row, live)
got, got_scale = h.read_keys(cache, page[:2], 2 * PAGE)
at = torch.tensor([7, PAGE + 63], device=dev)
check("Hy4 keys: used places", torch.equal(got[at], code[:2]) and torch.equal(got_scale[at], scale[:2, 0]))
check("Hy4 keys: nothing else changed", int((cache != before).sum()) <= 2 * 132 and torch.equal(cache[[0, 1, 2, 4]], before[[0, 1, 2, 4]]))

# n-gram tables in 8 bits: the same numbers in bf16 through vLLM's own kernel
rows8 = torch.randint(0, 256, (1000, 96), dtype=torch.uint8, device=dev)
rows8 = torch.where((rows8 & 127) == 127, 0, rows8).view(F8)  # no NaN
scales, gamma = (torch.rand(1000, device=dev) + .1).bfloat16(), torch.randn(16, 96, device=dev).bfloat16()
hashes = torch.randint(-1, 1300, (300, 16), dtype=torch.int32, device=dev)  # some outside of the table
want = h.stock_lookup_norm(rows8.float().bfloat16(), scales, hashes, 100, 1100, gamma, torch.bfloat16)
got = h.lookup_norm(rows8, scales, hashes, 100, 1100, gamma, torch.bfloat16)
into = h.lookup_norm(rows8, scales, hashes, 100, 1100, gamma, torch.bfloat16, out=torch.empty_like(got))
check("Hy4 n-gram table in 8 bits", got.shape == want.shape and ((got.float() - want.float()).abs() <= want.float().abs() / 128 + 1e-6).all() and torch.equal(got, into), f"{(got != want).float().mean().item():.1e} differ in the last bit")

# The scores of a prompt: sizes that fill no tile, FP8 numbers, against double
from vllm_fitq.mistral5 import e4m3_values, prompt_scores

table = e4m3_values(dev)
for tokens, keys, heads in ((1, 1, 1), (70, 131, 8), (130, 300, 32)):
    v = table[torch.randint(0, 126, (tokens, heads, 128), device=dev).int()]
    k = table[torch.randint(0, 126, (keys, 128), device=dev).int()]
    w, s = torch.randn(tokens, heads, device=dev), torch.rand(keys, 1, device=dev) + .5
    want = ((v.double().reshape(-1, 128) @ k.double().T).relu().view(tokens, heads, keys) * w.double()[:, :, None]).sum(1) * s.double().view(1, -1)
    got = prompt_scores(v, w, k, s)
    check(f"prompt scores {tokens}x{keys}, {heads} heads", got.shape == want.shape and ((got.double() - want).abs().max() / want.abs().max().clamp(min=1e-30)).item() < 1e-5)

# the workspace reserved for attend() covers what it holds
from vllm_fitq.sparse_mla import AT_ONCE, FUSED, attend_rows, workspace  # from FUSED tokens on nothing is held

for heads, dim, values, width in ((64, 512, 512, 2176), (64, 576, 512, 2048)):
    rows = torch.randn(6000, dim, device=dev).bfloat16()
    q = torch.randn(FUSED - 1, heads, dim, device=dev).bfloat16()
    index = torch.stack([torch.randperm(6000, device=dev)[:width] for _ in range(FUSED - 1)]).int()
    attend_rows(q, rows, index, 1 / 16, sinks=torch.zeros(heads, device=dev), values=values)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    out = attend_rows(q, rows, index, 1 / 16, sinks=torch.zeros(heads, device=dev), values=values)
    held = torch.cuda.max_memory_allocated() - base - out.numel() * 2
    check(f"attention workspace, {heads} heads, width {width}", 0 < held <= workspace(AT_ONCE, width, heads, dim, values), f"held {held / 2**20:.0f} MiB, reserved {workspace(AT_ONCE, width, heads, dim, values) / 2**20:.0f} MiB")

print("FAILED" if bad else "ALL OK")
sys.exit(bool(bad))
