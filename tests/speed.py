"""Speed of a running server: speed.py PORT. Writing speed excludes the time to the first token; prompt text is this repo's own source and docs."""
import json, pathlib, sys, time, urllib.request
B = f"http://127.0.0.1:{sys.argv[1]}/v1/"; M = json.load(urllib.request.urlopen(B + "models"))["data"][0]["id"]
def ask(text, n):
    body = dict(model=M, messages=[{"role": "user", "content": text}], max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options={"include_usage": True})
    t0 = time.perf_counter(); first = None
    for line in urllib.request.urlopen(urllib.request.Request(B + "chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:])
        if d["choices"] and first is None and any(d["choices"][0]["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")): first = time.perf_counter()
        use = d.get("usage") or None
        if use: u = use
    end = time.perf_counter(); first = first or end; return u["prompt_tokens"], u["completion_tokens"], first - t0, end - first
def drafts():  # drafting steps so far
    t = urllib.request.urlopen(B.replace("/v1/", "/metrics")).read().decode()
    return sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:spec_decode_num_drafts_total"))
P = {"essay": "Write a detailed essay about the history of lighthouses.", "code": "Write a complete Python module for a binary search tree with insert, delete, search, iteration, balancing and unit tests.",
     "json": "Output a JSON array of 60 fictional employees with id, name, email, department, salary and start_date. Only JSON."}
ask("Say hello.", 64); out = []
for k, p in P.items():
    r = []
    for _ in range(3):
        a = drafts(); _, n, _, d = ask(p, 1000); time.sleep(.5); steps = drafts() - a; r.append(((n - 1) / d, steps / d, n / max(steps, 1)))
    b = max(r); out.append(f"{k} {b[0]:.0f} ({b[1]:.1f} steps/s x {b[2]:.2f} tokens)")
print("writing tok/s:", ", ".join(out), flush=True)
R = pathlib.Path(__file__).resolve().parents[1]; text = "".join(p.read_text() for d in ("docs", "vllm_fitq", "kernels") for p in sorted((R / d).iterdir()) if p.suffix in (".md", ".py", ".cu", ".cuh", ".cpp"))
r = []
for i, size in enumerate((20000, 90000, 90000)):
    part = text[i * 7000 : i * 7000 + size]; n, _, t, _ = ask(f"Run {time.time()}\n{part}\nSummarise.", 4); r.append(f"{n} tokens {n / t:.0f}")
print("prompt tok/s:", ", ".join(r), flush=True)
