# Adding a model to vllm-fitq

The plugin lets unmodified vLLM run FITQ files. vLLM supplies the model code; the plugin replaces how the matrices are stored, loaded and multiplied. **Most models need no new code.** This guide covers checking that, and what to change when it isn't so.

Background: [running.md](running.md) for starting models that already work, [kernel-architecture.md](kernel-architecture.md), how each supported model is built in [models.md](models.md), the format in the FITQ specification, [1.0](https://github.com/Morrowmake/fitq/blob/231bc88e20e3c3f49fb6e76bb116a91d6ab42cad/FORMAT.md) and [2.0](https://github.com/Morrowmake/fitq/blob/v2.0.0/FORMAT.md).

## What a model needs

- vLLM supports the architecture itself, at full precision.
- A folder with `fitq_manifest.json` and its safetensors files (FITQ 2.0) or exactly one `.fitq` file (FITQ 1.0), plus the usual config and tokenizer files. Image models also need their preprocessor configs; uploads sometimes lack them.
- Enough GPU memory. A model can be split over cards by layers (`--pipeline-parallel-size N`). The dense/MoE core also accepts `--tensor-parallel-size 2` or `4`, subject to FITQ alignment and model-adapter restrictions.
- bf16 activations.

## How it fits together

| File | Role |
|---|---|
| `__init__.py` | Entry point. Registers `--quantization fitq` and `--load-format fitq` |
| `fitqfile.py` | Reads both versions of the format (memory-mapped). `part()` returns raw data, `plain()` an ordinary tensor |
| `quant.py` | `FitqConfig` decides which method each layer gets; `FitqLinearMethod` and `FitqMoEMethod` hold and run the matrices |
| `tp.py` | Plans TP shards and reads local tiles, scales and sign words without materialising full matrices on the card |
| `edits.py` | Applies published weight edits and LoRA adapters (`FITQ_EDIT`) |
| `drafter_copy.py` | Makes and reads a half-size copy of a drafter stored in fp32 (DeepSeek V4.1) |
| `loader.py` | Loads FITQ layers directly and passes everything else to the model's own `load_weights` |
| `unpack.py` | Turns a FITQ matrix back into ordinary weights |
| `qwen4_table.py` | Qwen4 and Flash-Next: the int8 n-gram table, on the card or the SSD |
| `engram.py` | DeepSeek-V4.1 `int8row` n-gram tables directly from the FITQ file: SSD with host-RAM row cache or full host-RAM placement |
| `dspark.py` | DSpark separate-draft config/loader compatibility shim |
| `ds_kv.py` | DeepSeek-V4.1 SM80 FP8 V4 / plain BF16 MLA KV shim |
| `vision.py` | DeepSeek-V4.1 vision tower and aligner: plans and loads each rank's local TP slice |
| `tp_guards.py` | Accept-or-reject rules for TP paths without an adapter (drafts, vision, DSpark PP layout) |
| `engram_lookahead.py` | Default-off advisory page-cache prefetcher for SSD Engram tables |
| `inkling.py` | Inkling 2: replaces vLLM's own expert layer |
| `deepseek41.py`, `q6k_table.py` | DeepSeek V4.1: attention exceptions, relay between cards, n-gram tables from a GGUF file |
| `mistral5.py` | Mistral 5 (NemoChonk): token selection on the A100, linear attention, inputs for drafters |
| `glm5next.py`, `sparse_mla.py` | GLM-5.3-Flash: selection of token groups and sparse attention on the A100, relay between cards |
| `hy4flash.py`, `hy4dfly.py` | Hy4 Flash and Hy4.1 Flash: attention with sinks, selection of token groups, n-gram tables; the built-in drafter |
| `from_ml5_fitq.py` | Turns one other layout of Mistral 5 into a FITQ file |
| `dflash2.py` | DFlash2 drafters |

### Two versions of the format

`FitqFile(path)` returns the same kind of object for both, so the rest of the plugin rarely needs to know which one it has:

| | FITQ 1.0 | FITQ 2.0 |
|---|---|---|
| Recognized by | one `.fitq` file | `fitq_manifest.json` (used if both are there) |
| `version`, `block` | 1, 0 | 2, 128 |
| Codes | t2 to t6 | fq0p5 to fq6 |
| Tiles in the file | by output, then input | by input, then output |
| Row scales in the file | fp16 | fp32 |
| Activation scales | one per token | one per 128 inputs |

- The 2.0 format leaves names and roles to the writer. `_usual_names()` turns what we have seen into the names of 1.0 files: experts stored as `gate_proj`, `up_proj` and `down_proj`, or as `w1` and `w2`, become `gate_up` and `down`; a drafter without a role of its own is recognised by its name (`mtp...`) or by layer numbers after the model's. Gate and up stay two records on disk (`halves()`) and are joined while loading. They must share code, unit, signs and rotation.
- `s_row(name)` returns the row scales as the kernels expect them (fp16 for 1.0, fp32 for 2.0), `streams(name, device)` the tiles in the 1.0 order. Use these two, not `part()`, for such data.
- `Shards` treats all files of a model as one long one. The positions in `tensors[name]["parts"]` count through it; `where(name, part)` gives the real file and position.
- `block` is the number of inputs that share an activation scale, 0 for a whole token.

Some 2.0 matrices do not suit the kernels: those without an input rotation, which the format doesn't mean for 8-bit inputs, and those whose number of inputs is not a multiple of 128. `fits_kernels()` finds them. Ordinary layers and output heads of that kind are unpacked to bf16; experts are refused.

While building the model, vLLM calls `FitqConfig.get_quant_method(layer, prefix)` for each layer:

| Layer | Result |
|---|---|
| Linear, stored as FITQ | `FitqLinearMethod` |
| Linear, stored unquantized | vLLM's `UnquantizedLinearMethod` |
| Output head | `FitqLinearMethod` with the file's head |
| Routed experts | `FitqMoEMethod` |
| Anything else | `None`: vLLM's normal path |

Then the loader runs `method.load(layer)` on each FITQ layer, sends the remaining tensors through the model's mapper, and **stops with an error if any FITQ matrix or model parameter is left over**. Keep that check: without it, a naming mistake becomes a model that runs and talks nonsense.

## Step 1: try it

    vllm serve MODEL_DIR --quantization fitq --load-format fitq --dtype bfloat16

If it starts, go to step 3. The checks in step 2 are meant to fail with a clear message rather than guess.

To see what the file contains:

    from vllm_fitq.fitqfile import FitqFile
    f = FitqFile("MODEL_DIR")
    print(f.names)                      # name prefixes: layers, experts, head, embedding
    for n, r in f.tensors.items():
        print(n, r["kind"], r.get("code"), r.get("shape"), r.get("rot_in"), r.get("rot_out"))

## Step 2: fix what doesn't match

### Names

`FitqConfig._base(prefix)` turns a vLLM layer name into the file's module path. `_records()` then lists the matrices behind a fused layer, using the model's `packed_modules_mapping` (for example `qkv_proj` -> `q_proj, k_proj, v_proj`).

Already handled:
- vision and audio layers, which are left to vLLM
- drafting layers: vLLM numbers them after the decoder layers, the file from 0
- K and V sharing one matrix: only `k_proj` is in the file
- one stored matrix that vLLM splits further
- layers vLLM renames: `apply_vllm_mapper()` receives the model's renaming rules, and `_records()` falls back to them

If a name doesn't resolve, extend `_base()` or `_records()`. Test for the layer or file property involved, not for the model's name, so related models work too.

### Linear layers

`FitqLinearMethod` handles a group of matrices if they share one input rotation. A group may include matrices stored unquantized (`exact`), which run as an ordinary bf16 multiply. At most four FITQ matrices fit in one group.

### Expert layers

`FitqMoEMethod` expects these records, with gate and up stored together:

    {base}.{expert}.gate_up     [2 * inner, hidden]      (without a gate: [inner, hidden])
    {base}.{expert}.down        [hidden, inner]

It needs a SiLU or tanh-GELU gate, or no gate and a squared ReLU, without bias, one input rotation shared by all `gate_up` matrices, and sizes within the kernel limits. Codes and inner sizes may differ per expert. `FitqMoEMethod.act` selects plain SiLU, SiLU with hard limits (`silu_clamp`) or tanh soft caps (`silu_softcap`), or GELU (`gelu_tanh`). Another activation needs a change to `struct Activation` in `kernels/experts.cu`. Padding tokens have expert id -1 and may have unset weights; the kernel returns 0 for them.

Some models bring their own expert layer instead of vLLM's shared one. `inkling.py` shows how to replace it: same constructor, same outputs, FITQ experts inside. Shared experts are ordinary linear layers and need nothing special.

### Layers vLLM always builds unquantized

Some models create a few layers without asking the quantization config. The loader unpacks those, but only for names it has been told about through `FitqConfig.may_unpack()`. To add one, extend it, or override it in a config class for that model. Do this only for small matrices: unpacked weights take 16 bits each.

### Lookup tables and other special parts

Ordinary `exact` and `int8row` embeddings are unpacked and loaded normally. If a table is too large for that, keep it as int8 and decode the rows on lookup. `qwen4_table.py` shows the pattern, on the card or from the SSD. Such a hook should:

- apply only when the config is a `FitqConfig` and the file has that table, and otherwise call vLLM's original code
- be safe to install twice
- be installed from both `maybe_update_config` and `__setstate__`, because the process that builds the model receives a pickled config

Hooks depend on vLLM internals, so recheck them after every vLLM update. `packedrow` tables are not supported yet.

### Custom operations

Kernels are called through `torch.library.custom_op` functions with a `register_fake` that returns only the output shape. Follow this for any new operation:

- `torch.compile` cannot trace into the kernels, and the fake keeps the number of rows symbolic.
- Tensors the kernel reaches only through addresses must still be passed as arguments, as `pool` is in `fitq_experts`.
- CUDA graphs replay GPU launches without running Python again, so nothing may depend on tensor values on the host.

## Step 3: check the answers

A model that starts and writes fluent text can still be wrong. In this order:

For FITQ 2.0, give the tests the model's folder instead of a `.fitq` file.

1. **Matrices:** `tests/test_math.py MODEL.fitq`. One matrix per code and rotation size; expect about 1% difference, 3% fails.
2. **Experts:** `tests/test_moe.py MODEL.fitq LAYER...`. Expect 1-1.5%, 5% fails.
   **FITQ 2.0 only:** `tests/test_blocks.py FOLDER` repeats the format's integer arithmetic step by step, so the kernels must agree with it up to rounding to bf16 (0.3% fails). It needs no model: the format's own test files have all 15 codes. Download `vectors_v2/e2e_256x512/` from [Morrowmake/fitq, tag v2.0.0](https://github.com/Morrowmake/fitq/tree/v2.0.0/vectors_v2) (`fitq_manifest.json` and `model.safetensors` are enough) and pass that folder.
3. **Unpacking:** `tests/test_unpack.py MODEL.fitq`. Expect about 1e-7.
4. **Whole model:** `tests/test_model.py` scores chat answers and documents with the kernels and with plain PyTorch. Expect the same likeliest token for 97% or more. Also run it once with a deliberate mistake (`torch-nocap`), to see that the test would notice one.
5. **Writing against reading:** `tests/test_decode.py PORT` on a running server. Writing uses recorded graphs and the small-batch kernels, a prompt does not. Expect 0.02-0.05 per token. Never run one matrix through two different approximations depending on the batch size: each may be accurate and the model still drifts.
6. **Behaviour:** a few questions with known answers, a long prompt, tool calls, and an image if the model takes them.
7. **Quality:** 50 to a few hundred exam questions against another quantization of the same model. Give reasoning models a generous token limit, and count cut-off answers separately from wrong ones.

The first three test the layers, not the wiring between them. The whole-model test does not catch a mistake shared by both runs. Only the last two catch a wrong name mapping between matrices of the same shape.

## Step 4: add drafting

Always try a drafter. The kernels take about the same time for 1 to 8 rows, so checking several guesses costs little more than writing one token. Models with experts are the exception: each row brings its own experts, so on DeepSeek V4.1 every extra draft adds about 1.9 ms to a 26 ms step. Measure two or three draft counts there.

- **Built in:** layers marked `"role": "mtp"` in the file. Pass `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`.
- **Separate model:** pass its folder as `model`. If it is ordinary safetensors, add `"draft_load_config": {"load_format": "safetensors"}`; otherwise it inherits `fitq`.

- **Separate model stored as FITQ:** records have the role `drafter`. The loader unpacks all of it to bf16, except a separate DeepSeek-V4.1 FITQ DSpark draft, which loads quantized through its own adapter (`deepseek41.py` / `dspark.py`); `dspark.py` defaults a separate safetensors draft to `load_format: safetensors` and keeps a FITQ draft on `fitq`.

**Run `tests/test_decode.py` again for every draft count you measure, not only once per model.** A drafter must never change the answers. If the result gets worse with some counts, the model's own state is being damaged.

Check the acceptance rate per position in the server log, not only the speed. The first positions must be accepted equally often whatever the draft count is. Near zero means a wiring mistake, because the answers stay correct. Compare with the authors' reference code: which layers feed the drafter and how they are numbered, how tokens are embedded, and where soft caps go. `dflash2.py` is an example.

vLLM loads a built-in drafter as a second model from the same file. The loader separates the two by role. A drafter may also build its own output head and embedding, which vLLM replaces with the main model's.

Measure 2, 3, 4 and 8 draft tokens on real prompts. More is better only while the guesses keep being accepted.

**Start every model again with its drafter after changing the loader or a drafter class.** The matrix tests don't touch that path.

## Step 5: write it down

Add the model to [models.md](models.md): how its layers differ, how the file stores them, and every special case with its reason. Add its speed to the table in the README, with the card and power limit.

## When the answers are wrong

Find the first layer that goes wrong instead of guessing. If llama.cpp runs the model, save its layer values through the evaluation callback (`cb_eval`) for a short prompt, and compare them with forward hooks on a cut-down copy of our model (`num_hidden_layers` of 3 to 9 loads in seconds). Everything matches up to one operation; then test that one offline with the reference's own input and output.

A file can have a quirk its records don't show. `fitqfile.CURIOSITIES` holds the ones we met, keyed by the file's signature.

## Common problems

| Symptom | Cause |
|---|---|
| `type fp8e4nv not supported`, or DeepGEMM: `Unsupported architecture` | vLLM code for newer cards. Try the options in [running.md](running.md) for NemoChonk; otherwise that part needs an A100 version |
| `cannot pickle mmap` | A file handle in the config. Reopen it in `__reduce__`, as `FitqFile` does |
| `--quantization fitq` ignored, vLLM's own quantization class used | Old settings in `config.json`. `override_quantization_method` handles this |
| Can't load image processor | The folder lacks `processor_config.json` or `preprocessor_config.json`. Take it from the original model |
| Hook works at first but not in the running model | Not installed again in `__setstate__` |
| `torch.compile` fails inside loading or kernels | Code not hidden behind a custom operation |
| `FITQ matrices have no layer in this model` | A name that `_base()` does not map, or a layer vLLM builds unquantized |
| `parameters were not in the file` | The opposite: vLLM expects something under another name |
| `weights are not in quad layout` | Weights copied without `quads()`, or the wrong input width |
| `matrices of another card's layers were loaded here` | A name mapped to the wrong layer number in a split model |
| Fluent nonsense | Matrices swapped, or the wrong sign vector |
| `test_decode.py` worse with a drafter, or only on later cards of a split model | Something writes into a cache it does not own. vLLM lays the caches of different layers over each other, so its reserved page 0 is not free memory: unused places in a step of fixed size must write nothing |
| Gibberish or very low scores on raw text, chat fine | A missing start token (chat templates add it, many tokenizers don't), or a chat model that can't handle raw text, like Gemma 4. Check with another engine, and judge by chat answers |
| Chat refused, missing tokenizer or model code | The folder needs `--trust-remote-code`. Read that code first |
| First start much slower than later ones | vLLM compiles and caches. Some environment variables are part of the cache key, so keep them the same |
| `missing or not ... bytes long` | An incomplete download of a FITQ 2.0 folder |
| `needs features this plugin does not have` | The file was made with an extension of FITQ 2.0. Look for another file of the model |

## Notes for the A100 80GB on x4 PCIe risers

- Weights cross the link once, at load. The TP=1 path rearranges packed data on the card. TP reads only the local file ranges and transforms those smaller tiles on CPU before copying them; unpacking a full matrix first would send several times more data.
- Loading reads ahead with several threads and overlaps reading with sending. For a file larger than system memory the drive sets the pace: put it on the fastest one.
- Never leave weights in system memory for the GPU to fetch at run time. A very large lookup table is the exception, because each token needs only a few rows.
- Pipeline parallelism sends the hidden state once per stage boundary; `VLLM_PP_LAYER_PARTITION` sets how many layers each card gets. Tensor parallelism also reduces partial outputs, and every shard must preserve the matrix's FITQ rotation and activation-block boundaries. Model adapters can have further TP restrictions.
