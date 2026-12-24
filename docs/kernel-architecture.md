# FITQ kernel architecture

How the CUDA kernels in `kernels/` multiply FITQ matrices without unpacking them. Section numbers (§) refer to the [format specification](https://github.com/Morrowmake/fitq/blob/231bc88e20e3c3f49fb6e76bb116a91d6ab42cad/FORMAT.md). Measurements and dead ends: [kernel-findings.md](kernel-findings.md).

## What is computed

A FITQ matrix is stored in a rotated basis, as 16x16 tiles of 2 to 6 bit codes (or plain 8 bit). For each input row `x` a layer does:

1. **Convert the input:** flip signs, apply a Hadamard transform in blocks of `rot_in`, find the row's largest absolute value `amax`, round to int8 (`a`), and keep the sum of `a` (`asum`).
2. **Multiply:** decode the weights to uint8 on the fly and accumulate `acc = sum(q * a)` in int32 on the tensor cores.
3. **Finish:** scale to float, undo the output rotation (`rot_out`), flip signs, store bf16.

        y = (256 * acc - c256 * asum) * (amax / 127) * unit * s_row / 256

   `c256` is 256 times the code's centre, so the subtraction is exact in integers (§9.3).

The int8 inputs are the main source of error: about 1% per ordinary layer and 1.2-1.5% per expert layer against an exact float product.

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
| `low_rank.cu` | Weight edits and LoRA adapters: `y + (x P) Q^T` in one launch |
| `read_rows.cpp` | Reads scattered table rows from an SSD with many threads |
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

A tile is 64 steps of 4 weights. Thread `l` of a warp decodes steps `l` and `32 + l`, which are exactly the weights its place in the tensor-core instruction needs. Word positions and shifts are therefore constants per thread, computed once before the loop (`Step<C>`). For 1 to 16 rows `keep` stops the compiler from recomputing them inside the loop to save registers.

| Codes | Method |
|---|---|
| t2, t2p5, t3 | Window of a circular bit stream, one multiply, one mask-and-add |
| t3p5, t4, t5, t6 | The same for the coarse part (one or two multiplies), plus 2, 3 or 4 fine bits per weight from separate words |
| plain8 | No decoding |

The kernel is compiled once per code and chosen by a `switch` per block. This is what lets one launch mix code types.

## The tensor-core step

Both forms use `mma.m16n8k32` with the same thread layout:

- `mma`: 16 input rows x 8 outputs. A warp owns 16 outputs, so it needs two per 32 inputs.
- `mma_few`: operands swapped, 16 outputs x 8 input rows. One per 32 inputs, so half the instructions. Used for up to 8 rows.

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

**Input conversion (`input.cu`).** One block per row, with the whole row in shared memory. This is why inputs are limited to 40,960.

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
| up to 8 | 16 | the same |
| up to 24 | 32 | shared memory, two quads ahead |
| more | 64 | shared memory, two quads ahead |

When there are enough blocks without slicing, each block finishes its outputs and writes bf16 instead of int32, and `add_up` only sums. With few tokens the inputs are sliced, and `activate` and `combine` add the slices.

Each expert is described by a 48-byte `ExpertMat` holding GPU addresses, so experts can have different codes and rotations. `rot_out` can hold a second value for the up half of `gate_up`. The struct is packed by Python; change both sides together.

## Limits

| Limit | Value |
|---|---|
| Matrices per launch | 4 |
| Outputs per matrix | multiple of 16 |
| Inputs | multiple of 16, at most 40,960 |
| `rot_in` / `rot_out` | at most 32,768 / 128 (the format only promises 4,096; Gemma 4 26B has 8,192) |
| Experts per layer | 1,024 |
| Expert sizes | hidden size a multiple of 128; inner size a multiple of 64 (128 without a gate), at most 8,192, and may differ between experts |
| Activation | SiLU gate, plain or with hard or tanh limits; GELU gate, tanh form; or no gate, squared ReLU with a tanh limit |
| Data type | bf16 in and out |

## Notes for the A100 80GB on x4 PCIe risers

- The kernels target compute capability 8.0. The A100 has no FP8, which is one reason for the int8 route.
- Keep everything the GPU computes with on the GPU. A Gen3 x4 link carries under 4 GB/s, several hundred times less than the card's own memory. It limits load time, not running speed.
- Splitting one layer over cards sends results through that link for every layer, so the plugin doesn't support it. Splitting a model by layers needs no kernel support and sends little.
- Large batches tend to hit the power limit before any other limit. There, fewer instructions and shared-memory reads per weight help; more parallelism does not.

## Changing the kernels

1. Edit, then run `python kernels/build.py`.
2. Run `tests/test_math.py`, `tests/test_moe.py` and `tests/test_unpack.py` on real files. They compare with the specification's reference decoder. Then run `tests/test_decode.py PORT` on a running server.
3. Compare speed with `kernels/stage_times.py` (time per expert stage, for any saved build) and `tests/speed.py` (a running server). Run both versions in turn on the same card. Short tests hide the power limit, so also try a few seconds of sustained load.
4. When comparing servers that use a drafter, compare **steps per second**. Tokens per second also depends on how well the drafter guesses the particular text.

Rebuild after any change of PyTorch or CUDA version.
