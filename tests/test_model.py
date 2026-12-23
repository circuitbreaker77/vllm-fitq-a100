"""Whole-model check: score fixed texts with the FITQ kernels and with plain PyTorch experts, then compare.

  test_model.py run MODEL_DIR KERNELS.json                          first: writes chat answers with the kernels and scores them
  test_model.py run MODEL_DIR OUT.json MODE [BATCH] KERNELS.json    MODE: torch or torch-nocap. Scores the same answers, writes none
  test_model.py compare OUT.json KERNELS.json                       one process per run, one free GPU

`torch` replaces the routed experts and the linear layers by unpacked bf16 weights (float32 maths in the experts), so the card
must hold the unpacked model. `torch-nocap` also runs every expert as plain SiLU, without limits: a deliberately wrong model that
shows how large a real mistake looks. BATCH limits the tokens per step: `torch` against itself with another BATCH is the model's own
rounding noise.

Two kinds of text are scored: chat answers written by the first run, and raw documents. Judge by the answers. Some chat models (Gemma 4)
are lost on raw text, where every rounding difference grows. The first run also rescores
its own greedy answer: one token at a time and all at once must agree.
"""
import json, os, pathlib, sys

R = pathlib.Path(__file__).resolve().parents[1]


def torch_experts(nocap):
    import torch
    from vllm_fitq.quant import FitqLinearMethod, FitqMoEMethod
    from vllm_fitq.unpack import unpack
    load = FitqMoEMethod.load

    def load_too(self, layer):
        load(self, layer)
        self.plain = []
        for part in (".gate_up", ".down"):
            names = [n for n in self.names if n.endswith(part)]
            block = torch.empty((len(names), *self.file.tensors[names[0]]["shape"]), dtype=torch.bfloat16, device="cuda")
            for i, n in enumerate(names):
                block[i] = unpack(self.file, n, "cuda", torch.bfloat16)
            self.plain.append(block)
        torch.cuda.empty_cache()

    def gate(kind, a, b, g, u):
        if kind == "gelu_tanh":
            return torch.nn.functional.gelu(g, approximate="tanh") * u
        if kind == "silu_clamp":
            g, u = g.clamp(max=a), u.clamp(-b, b)
        open_ = torch.sigmoid(g)
        if kind == "silu_softcap":
            g, u = a * torch.tanh(g / a), b * torch.tanh(u / b)
        return g * open_ * u

    def apply(self, layer, x, topk_weights, topk_ids, *_, **__):
        weights, ids = topk_weights, topk_ids
        kind, a, b = ("silu", 0, 0) if nocap else self.act
        up_all, down_all = self.plain
        out, x = torch.zeros(x.shape, device=x.device), x.float()
        for e in ids[ids >= 0].unique().tolist():
            row, slot = (ids == e).nonzero(as_tuple=True)
            g, u = (x[row] @ up_all[e].float().T).chunk(2, -1)
            out.index_add_(0, row, (gate(kind, a, b, g, u) @ down_all[e].float().T) * weights[row, slot, None].float())
        return out.to(torch.bfloat16)

    FitqMoEMethod.load, FitqMoEMethod.apply = load_too, apply

    def linear_load(self, layer):
        for p in layer.fitq.parameters():
            p.data = p.data.new_empty(0)  # make room: the packed copy is not used
        torch.cuda.empty_cache()
        unique = list(dict.fromkeys(self.names))
        rows = [self.file.tensors[n]["shape"][0] for n in self.names]
        self.plain = torch.empty((sum(rows), self.file.tensors[unique[0]]["shape"][1]), dtype=torch.bfloat16, device="cuda")
        for part, n in zip(self.plain.split(rows), self.names):
            part.copy_(self.file.plain(n, "cuda", torch.bfloat16))

    def linear_apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(x, self.plain, bias)

    FitqLinearMethod.load, FitqLinearMethod.apply = linear_load, linear_apply


CHATS = ("Write a detailed essay about the history of lighthouses.", "Write a Python module for a binary search tree with insert, delete and unit tests.",
         "Erkläre ausführlich, wie eine Dampfmaschine funktioniert, und rechne ein Beispiel zum Wirkungsgrad vor.")


def run(model, out, mode="kernels", *more):
    batch = next((m for m in more if m.isdigit()), None)
    ref = next((json.loads(pathlib.Path(m).read_text()) for m in more if not m.isdigit()), None)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", HF_HUB_OFFLINE="1")  # one process, so that the patch below applies
    import vllm_fitq
    from vllm import LLM, SamplingParams
    vllm_fitq.register()
    if mode != "kernels":
        torch_experts(mode == "torch-nocap")
    llm = LLM(model, quantization="fitq", load_format="fitq", dtype="bfloat16", max_model_len=8192, max_num_seqs=4,
              gpu_memory_utilization=0.92, enforce_eager=mode != "kernels", enable_prefix_caching=False,
              **({"max_num_batched_tokens": int(batch), "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if batch else {}))
    tok = llm.get_tokenizer()
    texts = [(R / "tests/texts" / n).read_text() for n in ("prose.txt", "code.txt", "notes.txt")]  # fixed copies: never edit them

    def score(ids):  # per position after the first: logprob of the given token, and the likeliest token
        lp = llm.generate({"prompt_token_ids": ids}, SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1), use_tqdm=False)[0].prompt_logprobs
        return [(d[t].logprob, next(k for k, v in d.items() if v.rank == 1)) for d, t in zip(lp[1:], ids[1:])]

    bos = tok.bos_token_id  # not every tokenizer adds it to raw text, and Gemma falls apart without it
    ids = [tok.encode(t)[:2500] for t in texts]
    ids = [i if bos is None or i[0] == bos else [bos] + i for i in ids]
    chat = lambda text: list(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, return_dict=False))
    if ref:
        answers = ref["answers"]
    else:  # [prompt ids, answer ids], sampled so that not every token is the likeliest one
        answers = [(c, list(llm.generate({"prompt_token_ids": c}, SamplingParams(max_tokens=2000, temperature=1.0, seed=1), use_tqdm=False)[0].outputs[0].token_ids))
                   for c in map(chat, CHATS)]
    res = {"ids": ids, "texts": [score(i) for i in ids], "answers": answers, "chats": [score(list(c) + a)[-len(a):] for c, a in answers]}
    result = f"RESULT {mode}: answer logprob " + " ".join(f"{sum(p for p, _ in t) / len(t):.4f}" for t in res["chats"]) + " | raw text " + " ".join(f"{sum(p for p, _ in t) / len(t):.4f}" for t in res["texts"])
    if ref:  # plain PyTorch experts are far too slow to write with
        pathlib.Path(out).write_text(json.dumps(res))
        return print(result)
    q = tok.apply_chat_template([{"role": "user", "content": "Explain how a lighthouse lens works, then write a Python function that sorts a list."}],
                                add_generation_prompt=True, tokenize=True, return_dict=False)
    o = llm.generate({"prompt_token_ids": q}, SamplingParams(max_tokens=400, temperature=0, logprobs=1), use_tqdm=False)[0].outputs[0]
    new = list(o.token_ids)
    puzzle = tok.apply_chat_template([{"role": "user", "content": "A bat and a ball cost $1.10 together. The bat costs $1 more than the ball. How much is the ball?"}],
                                     add_generation_prompt=True, tokenize=True, return_dict=False)
    sample = lambda n, **k: llm.generate({"prompt_token_ids": puzzle}, SamplingParams(max_tokens=2500, n=n, **k), use_tqdm=False)[0].outputs
    ends = lambda outs: [a.text.split("</think>")[-1].strip()[:70].replace("\n", " ") for a in outs]
    print("PUZZLE", mode, "greedy:", ends(sample(1, temperature=0)), "sampled:", ends(sample(4, temperature=0.7, seed=1)))
    res["answer"], res["steps"], res["rescored"] = o.text, [d[t].logprob for d, t in zip(o.logprobs, new)], score(list(q) + new)[-len(new):]
    pathlib.Path(out).write_text(json.dumps(res))
    d = [abs(a - b[0]) for a, b in zip(res["steps"], res["rescored"])]
    same = sum(t == b[1] for t, b in zip(new, res["rescored"]))
    print(result + f" | own answer, one by one vs at once: mean difference {sum(d) / len(d):.4f}, same choice {same}/{len(new)}")


def compare(ref, other):
    ra, rb = (json.loads(pathlib.Path(p).read_text()) for p in (ref, other))
    if ra.get("ids") != rb.get("ids") if "ids" in ra else [len(t) for t in ra["texts"]] != [len(t) for t in rb["texts"]]:
        sys.exit("the two runs scored different texts")
    if ra.get("answers") != rb.get("answers"):
        sys.exit("the two runs scored different answers: give the second one KERNELS.json")
    pairs = [(f"answer {i}", *p) for i, p in enumerate(zip(ra.get("chats", []), rb.get("chats", [])))] + [(f"raw text {i}", *p) for i, p in enumerate(zip(ra["texts"], rb["texts"]))]
    for name, x, y in pairs:
        n = len(x)
        print(f"{name}: {n} tokens, mean logprob {sum(p for p, _ in x) / n:.4f} -> {sum(p for p, _ in y) / n:.4f}, "
              f"mean |difference| {sum(abs(p[0] - q[0]) for p, q in zip(x, y)) / n:.4f}, same likeliest token {sum(p[1] == q[1] for p, q in zip(x, y)) / n:.1%}")


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
