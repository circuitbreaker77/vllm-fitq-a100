"""The A100 indexer for Mistral 5 against PyTorch's own FP8 conversion and a brute-force search in fp64. Needs one GPU, no model.

Selected positions may differ only where scores tie at the edge, so the sums of the selected scores are compared."""
import sys
from types import SimpleNamespace as NS

import torch
from vllm_fitq import mistral5 as m5
from vllm_fitq.quant import ops

torch.manual_seed(0)
dev, bad, F8 = "cuda", 0, torch.float8_e4m3fn


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", name, note, flush=True)


def fp8(v, floor=1e-10):  # reference: codes and scale of the last axis
    m, e = torch.frexp(v.abs().amax(-1, keepdim=True).clamp(min=floor).double() / 448)  # m in [0.5, 1): round up to a power of two
    s = torch.ldexp(torch.ones_like(m), torch.where(m == 0.5, e - 1, e)).float()
    return (v / s).clamp(-448, 448).to(F8), s


codes = torch.arange(256, dtype=torch.uint8, device=dev)
finite = (codes & 127) != 127
check("e4m3 table", torch.equal(m5.e4m3_values(dev)[finite], codes.view(F8).float()[finite]))

H, PAGE, LENS = 4, 64, [1, 63, 64, 700, 2048, 2049, 9000]
for scale in (1.0, 1e-3, 300.0):
    q = (torch.randn(500, H, 128, device=dev) * scale * torch.rand(500, H, 1, device=dev)).bfloat16()
    w = torch.randn(500, H, device=dev).bfloat16()
    got, got_w = ops().fp8_queries(q, w, m5.HEADS, 0.04, 1e-10)
    ref, s = fp8(q.float())
    check(f"queries x{scale}", torch.equal(got[:, :H].view(F8).float(), ref.float()) and not got[:, H:].any() and not got_w[:, H:].any()
          and torch.allclose(got_w[:, :H], w.float() * s[..., 0] * 0.04, rtol=1e-6))

for n in LENS:
    pages = -(-n // PAGE)
    order = torch.randperm(pages + 5, device=dev)[:pages].int()  # the request's pages, scattered in the cache
    k = torch.randn(n, 128, device=dev).bfloat16()
    gain, bias = (1 + 0.1 * torch.randn(128, device=dev)).bfloat16(), (0.1 * torch.randn(128, device=dev)).bfloat16()
    at = torch.arange(n, device=dev)
    slots = order[at // PAGE].long() * PAGE + at % PAGE
    cache = torch.zeros(pages + 5, PAGE, 132, dtype=torch.uint8, device=dev)
    ops().fp8_keys(k, gain, bias, 1e-6, slots, cache, 1e-10)
    f = k.float()
    normed = ((f - f.mean(-1, keepdim=True)) * torch.rsqrt(f.var(-1, unbiased=False, keepdim=True) + 1e-6) * gain.float() + bias.float()).bfloat16().float()
    ref, s = fp8(normed)
    flat = cache.reshape(pages + 5, -1)
    stored = flat[:, : PAGE * 128].reshape(-1, 128)[slots]
    scales = flat[:, PAGE * 128 :].contiguous().view(torch.float32).reshape(-1)[slots]
    off = (stored.contiguous().view(F8).float() != ref.float()).float().mean().item()  # the last bit of the norm can differ
    # The rest uses what is stored, so that rounding in the norm does not matter.
    kd, sd = stored.contiguous().view(F8).double(), scales.double()

    rows = min(n, 37)
    lens = torch.randint(1, n + 1, (rows,), device=dev).int()
    lens[-1] = n
    q = torch.randn(n, H, 128, device=dev).bfloat16()
    w = torch.randn(n, H, device=dev).bfloat16()
    vals, ws = ops().fp8_queries(q, w, m5.HEADS, 0.04, 1e-10)
    qd, wd = vals[:, :H].contiguous().view(F8).double(), ws[:, :H].double()

    def exact(token, upto):
        return (torch.relu(qd[token] @ kd[:upto].T) * wd[token, :, None]).sum(0) * sd[:upto]

    def compare(name, out, tokens, uptos):
        worst = 0.0
        for row, token, upto in zip(out, tokens, uptos):
            e, want = exact(token, upto), min(upto, out.shape[1])
            kept = row[row >= 0]
            if len(kept) != want or kept.unique().numel() != want or (kept.numel() and int(kept.max()) >= upto):
                return check(name, False, f"token {token}: {len(kept)} positions, expected {want}")
            best = e.topk(want).values
            worst = max(worst, ((best.sum() - e[kept.long()].sum()) / e.abs().sum().clamp(min=1e-30)).item())
        check(name, worst < 1e-6, f"loss of selected score {worst:.1e}")

    check(f"keys, {n} tokens", torch.equal(scales, s[:, 0]) and off < 2e-3, f"codes differing {off:.1e}")
    topk = torch.full((n, 2048), -7, dtype=torch.int32, device=dev)
    table = torch.zeros(rows, -(-16384 // PAGE), dtype=torch.int32, device=dev)
    table[:, :pages] = order
    m5.writing_topk(NS(seq_lens=lens[:, None], block_table=table), cache, vals[:rows], ws[:rows], topk[:rows], 16384)
    compare(f"writing, {n} keys", topk[:rows], range(rows), lens.tolist())

    # The prompt comes second in a block of gathered keys, behind another request of 100 tokens (its keys are any two pages of the cache).
    extra = 100
    ke = extra + torch.arange(1, n + 1, device=dev).int()
    pages_of = torch.zeros(2, max(pages, 2), dtype=torch.int32, device=dev)
    pages_of[1, :pages] = order
    chunk = NS(local_total_seq_lens=extra + n, max_local_total_seq_lens=extra + n, token_start=0, token_end=n, skip_kv_gather=False, block_table=pages_of,
               local_cu_seq_lens=torch.tensor([0, extra, extra + n], dtype=torch.int32, device=dev),
               cu_seqlen_ks=torch.full((n,), extra, device=dev, dtype=torch.int32), cu_seqlen_ke=ke)
    topk.fill_(-1)
    m5.prompt_topk([chunk], cache, vals, ws, topk, H)
    some = sorted(set(torch.linspace(0, n - 1, 25).int().tolist()))
    compare(f"prompt, {n} tokens", topk[some], some, [t + 1 for t in some])

print("FAILED" if bad else "ALL OK")
sys.exit(bool(bad))
