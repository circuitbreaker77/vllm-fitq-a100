# What we learned about the kernels

Measurements and dead ends behind the kernels described in [kernel-architecture.md](kernel-architecture.md). All on an A100 80GB PCIe, capped at 150 W unless noted. "Before" is the set of FITQ kernels we used until we wrote these.

**Origin.** Written from the FITQ specification and NVIDIA's documentation. The author had read two other sets of FITQ kernels first (mattbelli's, Apache-2.0, and one without a licence), so this is an independent rewrite, not a clean-room one. We compared the finished code with both: what matches is include lines, the wrapper around NVIDIA's `mma` instruction, the standard Hadamard butterfly and the constants of the format.

Later additions took design ideas, without copying code, from mattbelli's Apache-2.0 FITQ kernels (caller-owned workspace and output reuse, shared-sign pool cleanup, the ptxas build report) and from earlier open-source FITQ recipe small-token MoE patches (tile scheduling and route+convert).

## Small and large batches
- Fetching ahead hurts small batches (4 steps ahead: 3-5x slower) because many blocks already overlap. It helps mid-size batches, where few blocks fit: 40 rows went
  from 1.09x to 1.83x. Depth 3 is as good as 5.
- **Prompt reading is limited by the 150 W cap.** Sustained, 2048 rows, Gemma layer 0: before and after both ~2,010-2,030 tok/s at ~900 MHz and 150 W;
  at 200 W both ~2,460-2,510 at ~1,160 MHz. Going faster at 150 W means spending less energy per multiply (fewer shared-memory reads).

## Speed-up of ordinary layers (Gemma 4 31B, layers 0 and 31, input conversion included)
| Rows | 1 | 5 | 16 | 40 | 512 | 2048 |
|---|---|---|---|---|---|---|
| Speed-up | 1.26x | 1.33x | 1.42x | 1.83x | 1.06x | 1.01x |

Sustained at 5 rows (a drafting step): 0.72 -> 0.55 ms per layer (1.31x). Known loss: 4-bit gate/up with exactly 1 row (170-200 -> ~210 us).

## Experts (`experts.cu`)
Route, multiply gate/up, activate, multiply down, add up. Launch sizes depend only on tensor shapes, so CUDA graphs can record them.
- Tiles above 16 rows fetch inputs and weights into shared memory once per block (NVIDIA's guide: 16-byte async copies can bypass L1) and finish scaling and
  rotation there, so 16-bit results leave the block instead of 32-bit sums. This cut 2,048 rows from slower than before to 1.3-1.5x faster.
- **Swapped operands for up to 8 rows** (`mma_few`): weights take the 16-row side, half the instructions, same lane layout. Used for ordinary layers too; it removed
  the one known loss (4-bit gate/up, 1 row).
- Microseconds, before -> after, random routing, layer 20:

| Rows | 1 | 4 | 9 | 64 | 512 | 2048 |
|---|---|---|---|---|---|---|
| Qwen4 (256 experts, top 8) | 101 -> 58 | 245 -> 109 | 458 -> 170 | 739 -> 588 | 1424 -> 785 | 2717 -> 1943 |
| Flash-Next (512 experts, top 10) | 87 -> 68 | 138 -> 132 | 260 -> 233 | 1193 -> 1004 | 2141 -> 1872 | 4482 -> 3390 |

Ordinary layers after the operand swap (Gemma layers 0+31): 1 row 1.49x, 5 rows 1.55x. The table above and "Known loss" are from before it.

## Block shape of `large.cu`
Sustained, 27B, rows 2,048: 128 rows x 256 outputs beats the kernels from before by 4-24% per matrix at 150 W and 200 W; 128x128 lost up to 9%; 64x256 and 64x512 were worse than 128x256. Below ~300-500 rows the
smaller shapes often win because the wide one has too few blocks, hence the cost rule in `large_batch`.

## Later speed round
Started from a profile of 13 DeepSeek V4.1 layers writing one token at a time (150 W): the card was idle 42% of the time, waiting for the host.

| Change | Measured | Kept |
|---|---|---|
| The n-gram lookup as copy, host function (`cudaLaunchHostFunc`), copy: a full CUDA graph can record it | card busy 58% -> 93% | yes |
| `stream_quads`: every packed word goes once into shared memory; before, neighbouring lanes requested most words twice | t5 133 -> 98 us, t4 78 -> 72, t3 12.0 -> 10.7 | yes (t3p5 since the leaner loop below) |
| 8-bit weights stored as [16 outputs][64 inputs], so a warp reads 1,024 bytes in one run | 37.5 -> 31.8 us (42 MB) | yes |
| `activate` with 32 warps up to 128 pairs | DeepSeek, 1 token: 38 -> 23 us | yes |
| `finish` without branches around its reads | 9.7 -> 5.7 us (32,768 outputs) | yes |
| One matrix with an input per block of rows (DeepSeek's `wo_a`) | 52 -> 40 us for 1 token; 30% slower than bf16 for prompts | no: using both made writing and reading disagree |
| More slices per matrix (450 -> 700, 950, 1300 blocks) | multiply unchanged, `activate` slower | no |
| Unrolling only the slice loop of `finish` | no gain | no |

What limits the packed kernel now (t4, 66 MB, 1 row, 72 us): without the multiply 71, without decoding 57, without both 54. The card alone reads such a
matrix at 1.5-1.6 TB/s (about 43 us). So decoding costs 15-28 us (reduced since, see below).
Two or three quads ahead are no better than one.

`kernels/stage_times.py LIB.so MODEL.fitq LAYER ROWS...` times each stage of the expert layer for any saved build.

## Leaner loop for 1 to 16 rows
All on one card at 175 W, sustained, from recorded CUDA graphs. Results are bit-identical to those before.

| Work | Before | After |
|---|---|---|
| Qwen3.8 27B, all packed matrices, 1 row | 19.3 ms | 16.2 ms |
| The same, 6 rows (a drafting step) | 20.1 ms | 17.0 ms |
| Qwen4, one expert layer, 1 row | 55 us | 49 us |
| The same, 6 rows | 133 us | 104 us |
| Qwen3.8 27B on a server, 3 drafts | 36.8 steps/s | 41.6 steps/s |

- The t4 loop ran 177 instructions per quad, about 90 of them decoding. The rest was mostly the compiler recomputing constants of the thread. Now about 108.
- **Unpacking is free for t3, t5 and t6 (within 3%), not for t4 (17%) and t3p5 (13%)**: measured against the same kernel with the decoding taken out.
- Fetching the inputs one quad early: t3 6% faster, others unchanged.
- Without decoding and multiply the loop still reads only 1,050-1,200 GB/s. Bare copies cut into the same pieces reach 1,500, a plain sweep 1,840.
- No gain: two or three quads ahead; 250 to 1,000 blocks; giving every warp the same number of quads (crossing from one tile row to the next costs more than the balance wins); letting the last block of each output group do `finish`.
- Time small batches from a recorded graph. Launched from Python, every matrix takes about 107 us whatever its size.

## Power
Qwen3.8 27B, all packed matrices, one card, kernels from before the change above:

| Limit | 6 rows | 2,048 rows |
|---|---|---|
| 175 W | 19.9 ms | 603 ms |
| 200 W | 18.7 ms | 562 ms |
| 250 W | 17.3 ms | 514 ms |

## Against other 4-bit formats
Qwen3.8 27B on one card at 175 W, one request at a time, temperature 0, the same prompts through the same client. Size and speed only, no quality test.

| | FITQ 4.0 bits per weight, this plugin | INT4 (RedHatAI), stock vLLM | UD-Q4_K_S (Unsloth), llama.cpp |
|---|---|---|---|
| Files, with drafter | 15.4 GB | 19.5 GB | 16.7 GB, without the image part |
| Writing, no drafter | 52 tok/s | 61 tok/s | 45 tok/s |
| Writing, 3 drafts: essay / code / JSON | 94 / 108 / 131 tok/s | 98 / 100 / 120 tok/s | 73 / 80 / 98 tok/s |
| Prompt of 6,700 tokens | 2,951 tok/s | 2,153 tok/s | 1,095 tok/s |
| Prompt of 26,500 tokens | 2,724 tok/s | 1,985 tok/s | 1,130 tok/s |

- INT4 writes 19% faster without a drafter although it reads more bytes. With one the two are about even: our kernels take nearly the same time for 1 and for 6 tokens.
- The last column compares engines as well as formats.

## The input and output launches stay
Every group of matrices needs three launches: convert the input, multiply, finish the output. Upper limit of merging them, measured by emptying the other two (they still start, but do nothing):

| Work, 4 rows, 175 W | Complete | Emptied | Of a whole step |
|---|---|---|---|
| Qwen3.8 27B, all packed matrices | 16.6 ms | 15.5 ms | about 5% |
| Qwen4, one expert layer (convert, activate and add up emptied) | 82 us | 68 us | about 6% |

A real version would keep most of that work, so it was not built. 1,024 instead of 512 threads for the input changes nothing.

## Same token, same result
A token's result must not depend on how many tokens come with it: writing and reading the same text would drift apart. Ordinary matrices are bit-identical for 1 and 600 rows. Expert layers were not (0.7%): large batches stored gate and up as bf16 before the activation, small ones kept fp32, and the following int8 step rounded differently. Rounding to bf16 in both brought it to 0.003%.

## FITQ 2.0 (one scale per 128 inputs)

- Registers decide, not instructions. The first version of the 64-row expert kernel took 40% longer than for 1.0. Delaying the scaling by one step, so that no thread waits for fresh sums, changed nothing. The cause was 160 registers per thread instead of 121: only one block of threads per SM. Going block by block brought it to 128 registers and 5%. The same change in the kernel for large batches of ordinary layers made room for its widest shape: a dense layer (Muse Glimmer, 6 bits, 4,096 rows) went from 122 to 104 ms.
- What is left of the cost, on a dense layer with 2,048 rows and equal codes: 11-17%. The code matters too: fq6 takes 11% longer than fq3p5. With 4 rows the two versions are within 6%.
- nvcc 13.2 applied initial values written at a struct's members only to the first element of `Sums acc[G][2]`. Half the rows came out wrong. The sums are now set by a function.
- Small layers are faster in bf16. Qwen4's shared experts took 12.5 ms per 2,048 tokens as FITQ and 4.3 ms unpacked, and 1.1 against 0.7 ms per step when writing.
- Qwen4 fails `test_decode.py` in every version, also the INT8 release in plain vLLM. So writing and scoring disagree there without this plugin.

## Speed round of 2026-12-25
One card per comparison, 175 W, old and new kernels in turn. FITQ 1.0 results are bit-identical, except for single values in expert layers with few rows, which differ by the last bit of bf16 (another number of slices, so another order of adding).

| Change | Measured |
|---|---|
| Large batches: weights on the 16-row side of the instruction, rows on the 8-wide side | 467 -> 364 instructions per quad (t4); dense layers 3-10% faster in 1.0, 10-14% in 2.0 |
| Expert tiles of 128 rows from 57 rows per expert | 2,048 rows: Inkling 18%, GLM 7%, Qwen4 3-4% faster, together with the change above |
| Cost rule of `large_batch` fitted again; work that fits in one round costs one round | Qwen3.8 27B, 128-768 rows: 5-12% faster in all, together with the first change |
| FITQ 2.0, 9-16 rows: 3 blocks per SM instead of 4, so more registers | 7-22% |
| FITQ 2.0 input conversion in registers | conversion 6-15%, a dense layer with 1-4 rows 2-4% |
| Fewer slices for experts | 1 row up to 1.2x, 2 rows up to 1.07x, from 4 rows on unchanged |
| Sparse attention with bf16 products and fp32 sums, weights as two bf16 numbers | 1.3-1.4x for 1-8 tokens, 2.2x for prompts, half the reserved memory |
| Token selection of prompts in one kernel instead of one pass per head | 3.3x with 8,192 keys, 6x with 32,768 |

- **`__launch_bounds__(256, 1)` is not the same as `__launch_bounds__(256)`.** With a minimum of 1 block the compiler took 80 -> 102 registers in a kernel nobody had touched, and small tiles got 1-2% slower. 0 means no minimum.
- **Tests of kernels do not replace a server.** The first version of the new attention passed all of them and ruined Hy4.1: for prompts shorter than the list it gets a slice of a wider table, and the kernel ignored the stride. `test_pools.py` covers this now.
- **Single tokens move, the average does not.** On GLM-5.3-Flash any change in how the attention rounds moves a token's score by 0.084 on average (repeating a run: 0.03). The version before and this one are equally far from attention in fp32 (0.084 and 0.083 over 78,339 tokens); the averages agree within the error of the measurement.
- Two servers at different times are not a comparison if other cards are busy: the 27B seemed to read 3-22% slower. With both on one card and prompts in turn it reads 5-6% faster.

No gain, or not worth it:
- One tile per lane for 1-8 rows, with a weight layout of its own: 3% faster with 1 row, 10% slower with 4. It needs more slices, and `finish` then takes twice as long.
- Clamped addresses instead of row checks in the loop: -3 to +1.5%.
- `route` on a second stream beside the input conversion: 1-6% with 1 row. Not kept, because the stream comes from a pool shared with vLLM.
- Blocks of 256 rows, or 64 rows x 256 outputs, in `large.cu`.
- What is left with 1-4 rows: of 232 us for a dense layer, 52 are the launches and the input and output steps.

## Sparse attention in one kernel (`sparse_attention.cu`)
One layer, 175 W, recorded graph, against gather + two matrix products + a softmax kernel, ms:

| Tokens | GLM, 64 heads, 2,176 rows | Hy4, 32 heads, 2,048 rows | Hy4, 64 heads, 512 rows |
|---|---|---|---|
| 64 | 0.65 -> 0.52 | 0.57 -> 0.33 | 0.19 -> 0.16 |
| 2,048 | 20.5 -> 10.4 | 17.2 -> 6.7 | 6.0 -> 3.3 |

- **How rows are brought in decided most.** With 16 bytes of 32 different rows per warp, the kernel took 78% of its time without a single multiplication. Whole rows per warp: 15.2 -> 12.2 ms.
- **Bank conflicts:** 16-way instead of 4-way for the values, found with the profiler's source view. Another row order and padding: 12.2 -> 10.4 ms.
- 64 rows at a time instead of 32: 17.8 -> 15.5 ms, because the queries are reread half as often.
- No gain: another order of the multiplications; loading the next rows into the place of the first 16 as soon as these are used (slower); one bf16 number per weight would save only 10%.
- **Few tokens:** with each token's list split over the card and a second kernel to add the parts, 1-8 tokens looked 1.5-3.6x faster from Python and were 2x slower in a recorded graph. Not kept.
