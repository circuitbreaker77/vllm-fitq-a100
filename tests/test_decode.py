"""A running server: write an answer token by token, then score the same tokens in one pass. Both must agree. test_decode.py PORT [TOKENS]

Writing uses recorded CUDA graphs and the small-batch kernels, scoring a prompt does not: this finds errors only one of them has."""
import json, sys, urllib.request
B = f"http://127.0.0.1:{sys.argv[1]}/v1/"; n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
M = json.load(urllib.request.urlopen(B + "models"))["data"][0]["id"]
def go(**b): return json.load(urllib.request.urlopen(urllib.request.Request(B + "completions", json.dumps(dict(model=M, temperature=0, **b)).encode(), {"Content-Type": "application/json"}), timeout=900))["choices"][0]
bad = 0
for prompt in ("The lighthouse keeper opened the old journal and began to read:", "def merge_sort(items):\n    \"\"\"Sort a list.\"\"\"\n", "Die Geschichte der Stadt Hamburg beginnt"):
    a = go(prompt=prompt, max_tokens=n, logprobs=1, return_token_ids=True, ignore_eos=True); ids, new = a["prompt_token_ids"], a["token_ids"]; steps = a["logprobs"]["token_logprobs"]
    r = go(prompt=ids + new, max_tokens=1, prompt_logprobs=1)["prompt_logprobs"][len(ids):]
    at_once = [x[str(t)]["logprob"] for x, t in zip(r, new)]; first = sum(x[str(t)]["rank"] == 1 for x, t in zip(r, new)); d = [abs(p - q) for p, q in zip(steps, at_once)]
    ok = sum(d) / len(d) < 0.08 and first > 0.94 * len(new); bad += not ok
    print("ok " if ok else "BAD", f"{len(new)} tokens: mean difference {sum(d) / len(d):.4f}, largest {max(d):.2f}, same choice {first / len(new):.1%} | {a['text'][:60]!r}")
print("FAILED" if bad else "ALL OK"); sys.exit(bool(bad))
