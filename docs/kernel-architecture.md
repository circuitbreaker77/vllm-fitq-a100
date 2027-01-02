# FITQ kernel architecture

How the CUDA kernels in `kernels/` multiply FITQ matrices without unpacking them. Section numbers (§) refer to the [FITQ 1.0 specification](https://github.com/Morrowmake/fitq/blob/231bc88e20e3c3f49fb6e76bb116a91d6ab42cad/FORMAT.md); the kernels also run [FITQ 2.0](https://github.com/Morrowmake/fitq/blob/v2.0.0/FORMAT.md), see [below](#fitq-20-one-scale-per-128-inputs). Measurements and dead ends: [kernel-findings.md](kernel-findings.md).

## What is computed

A FITQ matrix is stored in a rotated basis, as 16x16 tiles of 0.5 to 6 bit codes (or plain 8 bit). For each input row `x` a layer does (FITQ 1.0):

1. **Convert the input:** flip signs, apply a Hadamard transform in blocks of `rot_in`, find the row's largest absolute value `amax`, round to int8 (`a`), and keep the sum of `a` (`asum`).
2. **Multiply:** decode the weights to uint8 on the fly and accumulate `acc = sum(q * a)` in int32 on the tensor cores.
3. **Finish:** scale to float, undo the output rotation (`rot_out`), flip signs, set outputs that the file switches off (`output_mask`) to 0, store bf16.

        y = (256 * acc - c256 * asum) * (amax / 127) * unit * s_row / 256

   `c256` is 256 times the code's centre, so the subtraction is exact in integers (§9.3). `s_row` is one scale per output, kept as the file stores it: fp16 in 1.0, fp32 in 2.0 (`row_scale`).

The int8 inputs are the main source of error: about 1% per ordinary layer and 1.2-1.5% per expert layer against an exact float product.

## FITQ 2.0: one scale per 128 inputs

FITQ 2.0 gives every block of 128 inputs its own activation scale (2.0, section 4), because its matrices are usually rotated in blocks of 128 only. Each block needs its own integer sum:

    y = (sum over blocks of scale[b] * acc[b]  -  centre * sum over blocks of scale[b] * asum[b]) * unit * s_row

- `convert` works out the scales and the second sum, which is a single float per row (`convert_block`). So the centre still costs one subtraction per output.
- `multiply` closes a block every two quads (`Sums<true>::close`): it applies the scale and adds to an fp32 sum. Between launches it stores these floats instead of int32.
- Large batches go block by block instead (`by_block`, in expert tiles of 32 rows and more and in `large.cu`): bring in 128 inputs, decode their weights once, then finish them for 8 rows after 8 rows. With the integer sums of all rows alive at once the expert kernel needed 160 registers per thread. Above 128, only one block of threads fits on an SM instead of two, and expert layers took 40% longer. Now it is 128. In `large.cu` it makes room for the 128 x 256 shape, which beats the older kernels by 4-24% per matrix on long-K dense layers at 150 and 200 W (see [kernel-findings.md](kernel-findings.md)).
- Slices of the inputs begin and end at whole blocks.
- The scales arrive like the inputs: one quad early, or through shared memory in the kernels for large batches.

**From integer to float without a conversion.** An int8 block sum stays below 128 * 127 * 255, which is less than 2^22. The accumulators therefore start at the bits of the float 1.5 * 2^23 instead of 0. Within that range, adding an integer to the bits equals adding it to the number, so the result can be read as a float and needs one subtraction. An fp32 addition runs at 64 per clock and SM on the A100. NVIDIA's table lists integer-to-float conversion at 16 for some generations; we did not confirm the value for compute capability 8.0.

**Two sets of kernels.** `B` in the templates selects the arithmetic: `false` for 1.0 (int32 until the end, as above), `true` for 2.0. `with_code<B>` compiles each set only for the codes that can occur in it, which keeps the 1.0 kernels as they were.

The sums are fp32, so a token's result can differ in the last bits with the batch size. In 1.0 they are exact integers.

**What it costs.** Qwen4-35B-A3B on the same card, 1.0 at 4.0 bits and 2.0 at 3.75: 96.9 and 95.1 steps per second when writing, 8,440-8,980 and 8,550-8,900 tok/s when reading 26K tokens. With equal codes, the expert layer takes about 5% longer at 2,048 rows and about 30% longer at 64.

## Files

| File | Contents |
|---|---|
| `codec.cuh` | Constants of each code type, and `Step<C>`: where a thread finds its bits and how it decodes them |
| `layer.cuh` | `Mat` and `Layer` descriptions, the two tensor-core steps, undoing the output rotation |
| `input.cu` | `convert`: input conversion |
| `small.cu` | `multiply` + `finish`: 1 to 16 rows |
| `large.cu` | `wide<ROWS, W>`: more than 16 rows |
| `linear.cu` | Checks the arguments and picks the kernel |
| `experts.cu` | The whole mixture-of-experts layer |
| `fp8_index.cu` | FP8 keys and queries for the token selection of Mistral 5 and GLM-5.3-Flash, converted in software |
| `sparse_attention.cu` | Sparse latent attention for prompts (GLM-5.3-Flash, Hy4 Flash) |
| `low_rank.cu` | Weight edits and LoRA adapters: `y + (x P) Q^T` in one launch |
| `read_rows.cpp` | Reads scattered table rows from an SSD with many threads |
| `engram_rows.cpp`, `engram_store.h` | Engram host row store and lookup wrapper |
| `ds_kv.cu` | Writes the 584-byte V4 FP8 MLA compressed KV records |
| `large_shape.h` | Block-shape cost model for ordinary matrices above 16 rows |
| `verify_ptxas.py` | Report-only ptxas register/spill parser |
| `ops.cpp`, `ops.h` | The operations PyTorch sees |
| `build.py` | Compiles everything into `vllm_fitq/_fitqk.so` |

## Three design rules

**1. A layer is one job.** Matrices that read the same input (q/k/v, gate/up) run in one launch, even with different code types. Launches have a fixed cost, and small matrices alone cannot fill the card.

**2. Loads are the bottleneck, so make each one count.** With 1 to 16 rows, the number of small load instructions limits speed, not memory bandwidth. The quad layout below exists for this.

**3. Launch sizes depend only on tensor shapes.** Never on values such as the expert routing. vLLM records the launches in CUDA graphs and replays them without running the host code again. Work the host must do each step, like reading table rows from the SSD, goes in with `cudaLaunchHostFunc`, which graphs can record. Unused blocks return immediately.

## Weight layout: quads

The file stores tiles one after another. At load time, four tiles that are neighbours along the inputs are interleaved word by word:

    file:     [n/16][k/16][word]
    kernels:  [n/16][k/64][word][4]

- One 16-byte load gives a thread the same word of four tiles.
- The threads of a warp together read whole 128-byte cache lines.
- The size is unchanged. Inputs are padded to a multiple of 64; the padded inputs are zero, so the padded weights do not matter.
- Plain 8-bit matrices use the same idea, with 16 outputs together: `[n/16][k/64][16][64]`, each group of 64 bytes reordered the same way. A warp reads 1,024 bytes in one run.
- `convert` writes the int8 inputs in the matching order, so one 16-byte load per row serves a quad.

The Python side does this in `quads()` in `vllm_fitq/quant.py`. The kernels check the byte size but cannot detect weights in the wrong order: that gives wrong answers, not an error.

## Decoding

A tile is 64 steps of 4 weights (fewer, longer steps in the smallest 2.0 codes; the threads still take 4 weights each). Thread `l` of a warp decodes steps `l` and `32 + l`, which are exactly the weights its place in the tensor-core instruction needs. Word positions and shifts are therefore constants per thread, computed once before the loop (`Step<C>`). For 1 to 16 rows `keep` stops the compiler from recomputing them inside the loop to save registers.

| Codes | Method |
|---|---|
| t2, t2p5, t3 (1.0) | Window of a circular bit stream, one multiply, one mask-and-add |
| t3p5, t4, t5, t6 (1.0) | The same for the coarse part (one or two multiplies), plus 2, 3 or 4 fine bits per weight from separate words |
| fq3p5, fq4, fq5 (2.0) | Exactly t3p5, t4 and t5 under new names; they share the kernel code |
| fq1p75, fq2, fq2p5, fq3, fq4p5, fq5p5, fq6 (2.0) | The same scheme with other window steps and 0 to 4 fine bits. fq6 is not t6 |
| fq0p5, fq0p75, fq1, fq1p25, fq1p5 (2.0) | A step yields 16 or 8 weights. Each thread computes the step it needs and takes its four |
| plain8 | No decoding |

The kernel is compiled once per code and chosen by a `switch` per block. This is what lets one launch mix code types.

## The tensor-core step

Both forms use `mma.m16n8k32` with the same thread layout:

- `mma`: 16 input rows x 8 outputs. A warp owns 16 outputs, so it needs two per 32 inputs.
- `mma_few`: operands swapped, 16 outputs x 8 input rows. One per 32 inputs, so half the instructions. Used for up to 8 rows, and for groups of 8 rows in the kernels for large batches: there both take as many instructions, but the 16-row side needs its operands in consecutive registers. The decoded weights can be produced that way, the rows would have to be copied (about 100 of 467 instructions per quad).

## Ordinary layers

Blocks work on groups of 128 outputs, 16 per warp with 8 warps, because the output rotation spans at most 128.

**1 to 16 rows (`small.cu`).** A single layer has too few outputs to fill the card, so the inputs are cut into slices as well. The number of slices aims at about 450 blocks, around 4 per SM on an A100. `multiply` writes int32 sums per slice; `finish` adds them and does the rest. Each warp copies a quad's packed words once into a small shared buffer, one quad ahead (`stream_quads`), because its threads need the same words. The inputs of the next quad are asked for at the same time; otherwise every step waits for memory twice. Reading further ahead gains nothing: many blocks overlap and hide the latency. The loop handles two quads per turn, one per buffer, so that all addresses are constants. Plain 8-bit weights are read directly.

**More than 16 rows (`large.cu`).** Decoding a weight costs more than multiplying it once, so a warp decodes each weight once and uses it for all 64 or 128 rows of the block. Only one or two of these blocks fit on an SM, so latency has to be hidden another way: rows and weights are copied into shared memory a few quads ahead with 16-byte `cp.async` copies. Three buffers were as good as five. The block finishes its own outputs.

There are three block shapes. The wide one gives each warp 32 outputs, which halves how often the input rows are reread from shared memory, so it does the least work per token. It needs enough blocks to fill the card, though. `large_batch` estimates the time of each shape from the number of blocks and picks the shortest.

| Rows x outputs | Best for |
|---|---|
| 64 x 128 | few rows |
| 128 x 128 | in between |
| 128 x 256 | long prompts, and matrices with many outputs |

The costs in `large_batch` were measured with the 1.0 kernels; FITQ 2.0 uses the same numbers. The wide 128 x 256 shape is only considered when K >= 2048 and every matrix has at least 2048 outputs; its relative block cost is 1.8 on 74-SM SM80 parts (CMP 170HX 64GB; 72 KiB shared memory per block), and ties or near-ties prefer a W=1 shape. Short-K or narrow layers therefore stay on 64 x 128 or 128 x 128 instead of regressing on the wide shape.

**Reaching the kernel.** Eager calls from `FitqLinearMethod.apply` go straight to the `_fitqk.linear` op, which skips the Python custom-op wrapper. `torch.compile`, tracing, fake tensors and CUDA-graph capture keep the `fitq::linear` custom op, so its schema and fake kernel stay in effect there.

**Input conversion (`input.cu`).** One block per row, with the whole row in shared memory. This is why inputs are limited to 40,960. FITQ 2.0 with rotation blocks of up to 128 has a kernel of its own, `convert_regs`: a warp takes 128 inputs from memory to int8 in registers, without shared memory.

## Expert layers

`experts.cu` handles one layer with gated experts. Gate and up are stored as one matrix.

| Stage | Work |
|---|---|
| `route` | One block sorts the (token, expert) pairs by expert and cuts them into tiles of at most R rows |
| `convert` | Shared with ordinary layers; all experts read the same converted input |
| `multiply_experts<R>` | Gate and up for every tile |
| `activate` | Per pair: finish gate and up, compute `act(gate) * up` (or `act(up)`, for experts without a gate), rotate and convert it for that expert's down matrix |
| `multiply_experts<R>` | Down for every tile |
| `add_up` or `combine` | Weighted sum over each token's experts |

R depends on the average number of rows per expert:

| Rows per expert | R | Reads |
|---|---|---|
| up to 2 | 8, swapped operands | weights as in `small.cu`, rows direct from memory |
| up to 8 (FITQ 2.0: 2) | 16 | the same |
| up to 24 | 32 | shared memory, two quads ahead (2.0: 128 inputs at a time) |
| up to 56 | 64 | the same |
| more | 128 | the same |

When there are enough blocks without slicing, each block finishes its outputs and writes bf16 instead of int32, and `add_up` only sums. With few tokens the inputs are sliced, and `activate` and `combine` add the slices. The number of slices aims at 150 blocks (FITQ 2.0: 100), fewer than for ordinary layers: with one or two tokens the extra slices cost more in `activate` and `combine` than they gain.

Each expert is described by a 48-byte `ExpertMat` holding GPU addresses, so experts can have different codes and rotations. `rot_out` can hold a second value for the up half of `gate_up`. The struct is packed by Python; change both sides together.

## Sparse attention for prompts

In GLM-5.3-Flash and Hy4 Flash every token attends to its own list of up to 2,176 cached rows, which serve as keys and as values. `sparse_attention.cu` takes one block per token:

- 32 or 64 rows at a time come into shared memory. They are scored, turned into weights against a running reference (online softmax) and added to the result at once. So every row is read once and nothing is stored in between.
- Products are bf16 with fp32 sums. A weight is split into two bf16 numbers.
- 16-byte loads from shared memory serve 8 lanes at a time. Padding and the order of the rows make sure that these meet in none of the 32 banks.

Below 64 tokens there are too few blocks to fill the card, and `sparse_mla.py` uses PyTorch's matrix products instead, as for shapes other than 32 or 64 heads with rows of 512 or 576 numbers.

## Limits

| Limit | Value |
|---|---|
| Matrices per launch | 4 |
| Outputs per matrix | multiple of 16 |
| Inputs | multiple of 16 (FITQ 2.0: of 128), at most 40,960 |
| `rot_in` / `rot_out` | at most 32,768 / 128 (the format only promises 4,096; Gemma 4 26B has 8,192) |
| Experts per layer | 1,024 |
| Expert sizes | hidden size a multiple of 128; inner size a multiple of 64 (128 without a gate or with FITQ 2.0), at most 8,192, and may differ between experts |
| Activation | SiLU gate, plain or with hard or tanh limits; GELU gate, tanh form; or no gate, squared ReLU with a tanh limit |
| Data type | bf16 in and out |

## Notes for the A100 80GB on x4 PCIe risers

- The kernels target compute capability 8.0. The A100 has no FP8, which is one reason for the int8 route.
- Keep everything the GPU computes with on the GPU. A Gen3 x4 link carries under 4 GB/s, several hundred times less than the card's own memory. It limits load time, not running speed.
- Splitting one layer over cards (tensor parallelism) is supported for dense and MoE layers with TP=1/2/4; it sends partial sums through that link for every layer. Splitting a model by layers needs no kernel support and sends little. See [tensor-parallelism.md](tensor-parallelism.md).
- Large batches tend to hit the power limit before any other limit. There, fewer instructions and shared-memory reads per weight help; more parallelism does not.

## Changing the kernels

1. Edit, then run `python kernels/build.py` (writes the report-only ptxas register/spill report; see [testing.md](testing.md#build-check-l2)).
2. Run `tests/test_math.py`, `tests/test_moe.py` and `tests/test_unpack.py` on real files. They compare with the specification's reference decoder. For FITQ 2.0 also run `tests/test_blocks.py`, which allows only for bf16 rounding ([how to get its files](adding-models.md#step-3-check-the-answers)). When comparing two builds bit by bit, use the same card for both: PyTorch's random numbers depend on the number of SMs, which differs between A100 cards. Then run `tests/test_decode.py PORT` on a running server.
3. Compare speed with `kernels/stage_times.py` (time per expert stage, for any saved build) and `tests/speed.py` (a running server). Run both versions in turn on the same card. Short tests hide the power limit, so also try a few seconds of sustained load.
4. When comparing servers that use a drafter, compare **steps per second**. Tokens per second also depends on how well the drafter guesses the particular text.

Rebuild after any change of PyTorch or CUDA version.
