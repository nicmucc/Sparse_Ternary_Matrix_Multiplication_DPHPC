# TriLM inference on the RTX 5060 Ti

TriLM 830M generated tokens **1.14× as fast as fused FP16 dense** at batch 1 using dense prefill and fused warp SPR decode. After a 512-token prompt, decode took 19.97 ms/token with SPR and 22.72 ms/token with fused dense. Producing the same 65-token answer took **1.305 s versus 1.481 s**, a saving of 176 ms (12%). Against the original PyTorch model with separate dense projections, decode speedup was 1.24×. Fused SPR beat fused dense in all eight paired trials at each prompt length. [Job 7588 raw timings](runs/7588/decode-variants-7588.log)

## What each implementation does

All methods use the same checkpoint for a given model size. **Prefill** processes the prompt, builds the attention KV cache, and selects the first output token. **Decode** reuses that cache and feeds back one token at a time. Switching from dense prefill to SPR decode keeps the cache from the dense forward pass.

| Implementation | Projection computation |
|---|---|
| Dense | Original bias-free PyTorch FP16 linear layers. Q, K, V, gate, and up each have their own call. PyTorch selects the underlying CUDA routine. |
| Fused dense | One FP16 dense linear call for Q/K/V and one for gate/up. O and down remain separate. This is the matched baseline for fused SPR. |
| Classic SPR v8 | Packs the exact ternary weights by output-column group and retains each matrix’s scale. One thread handles an input row for each group. At batch-1 decode, only one thread in each 128-thread block has a row to process. |
| Flipped v8 | Uses the same accumulation as classic v8 and swaps the grid axes. The width/grid sweep tested it at width 4. |
| Warp SPR | Uses 32 lanes to share the reduction work for one group of four output columns at batch 1. Each projection has its own call. |
| Fused warp SPR | Uses the warp kernel for all seven projections. It groups Q/K/V into one launch and gate/up into another, preserving each matrix’s scale. O and down use separate warp calls. |

The sparse methods replace the transformer linear projections. Attention, normalization, the FP16 vocabulary head, and token selection still run in the model. Weight packing and transfer to the GPU happen once before timing. [Model loading](model.py) · [CUDA kernels](spr_linear.cu) · [Fusion and timing code](test_decode_variants.py)

## Full-model generation

Job 7588 used batch 1, width 4, and eight trials per configuration and prompt length. The model generated its own greedy answer in each trial. All **144 timed trials** matched the dense reference tokens for the corresponding prompt. Warp and fusion were tested on 830M. The 390M runs tested switching from dense prefill to classic SPR decode.

Each cell gives the median for that configuration. First-token time starts with token IDs already on the GPU and includes prefill and first-token selection. Request time is the sum of that time and 64 further decode steps within each trial. Tokenization, model loading, compilation, and benchmark-only installation of the decode variant are outside those intervals. Medians are taken separately, so rounded phase medians need not sum to the median request time. [Trial implementation](test_decode_variants.py) · [Timing records](runs/7588/decode-variants-7588.log)

| Model | Prefill / decode | 128-token prompt: first token (ms) | Decode (ms/token) | Request (s) | 512-token prompt: first token (ms) | Decode (ms/token) | Request (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 390M | Dense / dense | 26.23 | 24.03 | 1.566 | 26.24 | 24.29 | 1.581 |
| 390M | Classic SPR / classic SPR | 28.79 | 22.47 | 1.466 | 73.81 | 22.78 | 1.532 |
| 390M | Dense / classic SPR | 26.12 | 22.50 | 1.466 | 26.18 | 22.79 | 1.484 |
| 830M | Dense / dense | 27.06 | 24.50 | 1.595 | 27.12 | 24.67 | 1.606 |
| 830M | Classic SPR / classic SPR | 45.82 | 22.66 | 1.496 | 147.15 | 22.83 | 1.609 |
| 830M | Dense / classic SPR | 26.97 | 22.64 | 1.476 | 27.09 | 22.85 | 1.489 |
| 830M | Dense / fused dense | 27.02 | 22.57 | 1.472 | 27.04 | 22.72 | 1.481 |
| 830M | Dense / warp SPR | 27.06 | 20.08 | 1.313 | 27.21 | 20.27 | 1.325 |
| 830M | Dense / fused warp SPR | 27.00 | 19.79 | 1.294 | 27.14 | 19.97 | 1.305 |

On 830M, switching to dense prefill cut the 512-token first-token time from 147.15 to 27.09 ms while classic SPR decode stayed near 22.84 ms/token. Replacing classic SPR decode with the warp kernel added 12.7–12.8% decode throughput. Fusion added another 1.5% over separate warp projections at both prompt lengths. The fused-to-fused paired decode speedups were 1.1406× at 128 tokens and 1.1382× at 512 tokens.

Holding both models resident has a memory cost. The dense and classic SPR model tensors together occupied 1.160 GB for 390M and 2.350 GB for 830M, in decimal units. Dense alone occupied 0.785 and 1.668 GB. Sharing the backbone while retaining both projection formats gives estimated footprints of 0.954 and 2.041 GB. These figures count model tensors only. KV caches, activations, extra fusion buffers, and allocator overhead also contribute to peak device memory. [Model byte counts](runs/7588/decode-variants-7588.log)

## Classic v8 across sizes, widths, and grid orders

All 12 comparisons in job 7537 completed on the same physical GPU. Each cell is the median paired speedup, computed as dense time divided by SPR time. Above 1 favors SPR. Column labels give batch size and prompt tokens per sequence. Each configuration used eight pairs with alternating run order and fixed reference decode inputs. [Job status](runs/7537/status.csv) · [Full summary with order splits and win counts](runs/7537/summary.csv)

| Model | Width / grid | Prefill 1/128 | Prefill 1/512 | Prefill 4/128 | Decode 1/128 | Decode 1/512 | Decode 4/128 |
|---|---|---:|---:|---:|---:|---:|---:|
| 390M | 2 classic | 0.894 | 0.305 | 0.311 | 1.089 | 1.093 | 0.895 |
| 390M | 4 classic | 0.935 | 0.393 | 0.402 | 1.091 | 1.089 | 0.913 |
| 390M | 8 classic | 0.474 | 0.190 | 0.193 | 0.707 | 0.708 | 0.687 |
| 390M | 4 flipped | 0.917 | 0.398 | 0.406 | 1.098 | 1.101 | 0.916 |
| 560M | 2 classic | 0.690 | 0.201 | 0.208 | 1.096 | 1.096 | 0.909 |
| 560M | 4 classic | 0.880 | 0.278 | 0.284 | 1.070 | 1.072 | 0.908 |
| 560M | 8 classic | 0.363 | 0.137 | 0.140 | 0.575 | 0.572 | 0.566 |
| 560M | 4 flipped | 0.896 | 0.285 | 0.293 | 1.090 | 1.087 | 0.911 |
| 830M | 2 classic | 0.469 | 0.133 | 0.138 | 1.086 | 1.086 | 0.913 |
| 830M | 4 classic | 0.641 | 0.198 | 0.205 | 1.051 | 1.050 | 0.884 |
| 830M | 8 classic | 0.271 | 0.094 | 0.099 | 0.393 | 0.395 | 0.390 |
| 830M | 4 flipped | 0.625 | 0.196 | 0.202 | 1.089 | 1.090 | 0.918 |

Classic widths 2 and 4 and flipped width 4 won every batch-1 decode pair at both prompt lengths for all three model sizes. Width 8 lost every pair. Dense won every prefill and batch-4 decode pair. The fastest batch-1 configuration in this sweep was flipped width 4 on 390M and 830M, and classic width 2 on 560M.

The earlier 390M width-4 decode result survived order reversal. At 128 tokens the median was **1.0918× dense-first and 1.0901× SPR-first**, with 8/8 SPR wins. At 512 tokens the corresponding results were **1.0905× and 1.0886×**, also 8/8. Job 7536 measured 1.091× and 1.088× at those lengths. Job 7588 measured about 1.07× for classic SPR in its greedy-generation benchmark. [Order-reversal trials](runs/7537/1/pairs.csv) · [Greedy-generation trials](runs/7588/decode-variants-7588.log)

## Individual projection timings

In job 7537, each configuration measured seven projections in the first, middle, and last transformer blocks at four input row counts, with warm and evicted cache. Classic and flipped SPR together won **0/2,016** isolated comparisons (0/168 in every run), despite their whole-model batch-1 decode wins. Those timings alone cannot explain the whole-model result. [Archived run directories with projection CSVs](runs/7537/)

Job 7588 found isolated wins with the warp kernel on actual 830M decode activations. Entries below are microseconds for one projection or projection group. The group timings use one fused call for dense and one fused call for warp SPR. Lower is faster. [Projection records](runs/7588/decode-variants-7588.log)

| 830M block and projection | Dense warm | Warp SPR warm | Dense evicted | Warp SPR evicted |
|---|---:|---:|---:|---:|
| 0 K | 12.29 | 10.24 | 23.55 | 14.34 |
| 12 gate | 22.53 | 34.82 | 49.15 | 55.30 |
| 0 Q/K/V | 24.58 | 26.62 | 53.25 | 45.06 |
| 12 Q/K/V | 24.58 | 34.82 | 51.20 | 57.34 |
| 0 gate/up | 71.68 | 57.34 | 83.97 | 97.28 |
| 12 gate/up | 71.68 | 57.34 | 83.97 | 96.26 |

The block-0 K matrix is 86.0% zero. Moving from classic SPR to warp SPR cut its evicted time from 28.67 to 14.34 µs, beating dense by 1.64×. Dense remained faster on the middle-block gate in both cache conditions. The two sampled gate/up groups favored fused SPR warm and fused dense after eviction. Layer, sparsity, and cache state all matter when choosing an implementation. [830M weight statistics](runs/7537/9/weights.csv) · [Microbenchmark](test_decode_variants.py)

### Interpreting effective GB/s

The original projection benchmark divides logical operand bytes by CUDA-event time. It counts the method’s stored weights including SPR metadata, one FP16 input read, and one FP16 output write. Both methods already have their weights on the GPU. For the warm 390M block-0 Q projection at batch 1, dense took 8.192 µs at 256.5 GB/s and classic SPR took 24.576 µs at 9.27 GB/s. Compression reduced the counted bytes and the longer call reduced the calculated rate further. Actual DRAM or PCIe traffic would require hardware counters. [Calculation and cache protocol](benchmark.py)

### Comparison with synthetic cuBLAS results

The separate RTX matrix suite uses resident FP32 operands, synthetic ternary weights, and dense cuBLAS SGEMM. For a 4096 × 14336 matrix at 99% zeros, classic v8 reached 16.0× at one input row and flipped v8 reached 6.43× at 4096 input rows. At 4096 rows the finer sweep bracketed the crossover between 92% and 94% zeros. The TriLM headline uses real checkpoint weights and the fused FP16 PyTorch baseline. [RTX report, pp. 2–3, 19, 22](../results/RTX_5060_Ti_benchmark.pdf)

## Correctness and reproducibility

Job 7535 checked all 168 projections of the 390M checkpoint against an FP32 reference, including inputs with 1, 8, and 129 rows. All 96 greedy token IDs matched across three prompts. Its isolated timings had a host-submission bias. Job 7536 used delayed CUDA events for the historical isolated results below. Job 7537 passed every prompt check and matched the reference tokens in all timed trials. Job 7588 checked the warp outputs against FP32 on captured decode activations before full-model timing. Token agreement covers the tested prompts and generation lengths. [Reference checks](verify.py) · [7537 correctness records](runs/7537/) · [7588 trials](runs/7588/decode-variants-7588.log)

The LLM experiments used an RTX 5060 Ti, PyTorch 2.8.0+cu129, FP16 model weights, eager execution with SDPA, and disabled FP16 reduced-precision reductions. The archived sweep records the per-run GPU UUID, checkpoint revision, driver, and library versions. For reproduction on an allocated compute node, use the checkpoint and environment settings in the archived submission, activate the Python environment so Ninja is on PATH, and run the benchmark from this directory. The decode-variant runner takes `390M` or `830M` with the matching `TRILM_CHECKPOINT` and width 4. Job 7587 exited during extension setup before measuring anything. Job 7588 completed the retry. [Sweep submission](runs/7537/submitted.sbatch) · [Sweep environment](runs/7537/0/environment.csv) · [Decode-variant runner](test_decode_variants.py) · [Setup failure](runs/7587/decode-variants-7587.log)

## Historical 390M measurements

<details>
<summary>Jobs 7535 and 7536: throughput, projection timings, and numerical errors</summary>

Slurm job 7536 on one GeForce RTX 5060 Ti (16,311 MiB, 32 MiB L2), studgpu-node01. Each rate is the median of five wall-clock trials after one warmup. Both models used identical resident input IDs, eager SDPA, batch-wide greedy argmax, and a dynamic KV cache. Prefill includes the last-position LM head and first token selection. Decode covers 64 additional single-position forwards. Rates count total tokens across the batch. Model loading, packing, tokenization, and compilation are outside the timed regions.

| Batch | Prompt tokens per sequence | Dense prefill tok/s | SPR prefill tok/s | SPR/dense | Dense decode tok/s | SPR decode tok/s | SPR/dense |
|---|---|---|---|---|---|---|---|
| 1 | 128 | 4596.88 | 4323.09 | 0.940 | 39.87 | 43.49 | 1.091 |
| 4 | 128 | 17847.58 | 7046.77 | 0.395 | 155.29 | 141.72 | 0.913 |
| 1 | 512 | 18518.09 | 7091.39 | 0.383 | 39.67 | 43.15 | 1.088 |

Job 7535 provides an independent end-to-end repeat on the same physical GPU. Its projection timings had a host-submission bias and are excluded from the projection table.

| Batch | Prompt tokens per sequence | Model | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| 1 | 128 | dense | 4448.28 | 37.96 |
| 1 | 128 | spr | 4195.42 | 41.79 |
| 4 | 128 | dense | 17397.59 | 148.57 |
| 4 | 128 | spr | 7010.71 | 137.2 |
| 1 | 512 | dense | 17867.77 | 37.8 |
| 1 | 512 | spr | 7051.63 | 41.4 |

### Projection timings

Job 7536 used PyTorch 2.8.0+cu129, CUDA 12.9, driver 615.71.09, Transformers 4.55.4, and native sm_120. GPU UUID was GPU-424afe07-7fe0-fb51-c3a8-bcf8f37453a6. The FP16 dense baseline is the original torch.nn.Linear. The candidate uses four output columns per SPR block, FP16 input and output, FP32 accumulation and gamma multiplication, and separate projections. Both ran with FP16 reduced-precision reductions disabled.

The three benchmark weights come from decoder block 0. Q (1024 × 1024) is 71.53% zero, gate (2560 × 1024) is 33.90% zero, and down (1024 × 2560) is 30.55% zero. M counts input rows, N counts output features, and K counts input features.

Each entry is the median of 31 CUDA-event intervals after 10 warmups. Warm samples repeatedly use the same operands. Evicted samples sweep a 128 MiB buffer before each interval. A four-million-cycle GPU delay before each start event lets the host enqueue the call ahead of execution. Timings include the input and output layout conversions. Effective GB/s counts one logical read of the method’s weight storage (including packed metadata for SPR), one FP16 input read, and one FP16 output write. This metric uses modeled operand bytes. Speedup is dense time divided by SPR time.

| M | N | K | L2 | Dense µs | SPR µs | Dense GB/s | SPR GB/s | Speedup |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 1024 | warm | 8.192 | 24.576 | 256.5 | 9.27 | 0.3333 |
| 1 | 1024 | 1024 | evicted | 14.336 | 34.816 | 146.57 | 6.55 | 0.4118 |
| 4 | 1024 | 1024 | warm | 6.144 | 30.72 | 344.0 | 7.82 | 0.2 |
| 4 | 1024 | 1024 | evicted | 14.336 | 41.984 | 147.43 | 5.72 | 0.3415 |
| 16 | 1024 | 1024 | warm | 6.176 | 36.864 | 350.18 | 7.85 | 0.1675 |
| 16 | 1024 | 1024 | evicted | 14.336 | 48.128 | 150.86 | 6.01 | 0.2979 |
| 128 | 1024 | 1024 | warm | 12.288 | 51.2 | 213.33 | 14.61 | 0.24 |
| 128 | 1024 | 1024 | evicted | 20.48 | 60.416 | 128.0 | 12.38 | 0.339 |
| 512 | 1024 | 1024 | warm | 28.672 | 120.864 | 146.29 | 19.2 | 0.2372 |
| 512 | 1024 | 1024 | evicted | 30.72 | 128.0 | 136.53 | 18.13 | 0.24 |
| 2048 | 1024 | 1024 | warm | 98.304 | 397.28 | 106.67 | 21.68 | 0.2474 |
| 2048 | 1024 | 1024 | evicted | 99.328 | 413.696 | 105.57 | 20.82 | 0.2401 |
| 1 | 2560 | 1024 | warm | 18.4 | 73.728 | 285.33 | 21.85 | 0.2496 |
| 1 | 2560 | 1024 | evicted | 24.576 | 95.2 | 213.62 | 16.92 | 0.2582 |
| 4 | 2560 | 1024 | warm | 10.24 | 75.776 | 514.8 | 21.54 | 0.1351 |
| 4 | 2560 | 1024 | evicted | 18.432 | 100.352 | 286.0 | 16.26 | 0.1837 |
| 16 | 2560 | 1024 | warm | 10.24 | 79.84 | 523.2 | 21.52 | 0.1283 |
| 16 | 2560 | 1024 | evicted | 18.432 | 102.4 | 290.67 | 16.78 | 0.18 |
| 128 | 2560 | 1024 | warm | 22.528 | 176.128 | 273.45 | 14.31 | 0.1279 |
| 128 | 2560 | 1024 | evicted | 26.656 | 181.248 | 231.11 | 13.91 | 0.1471 |
| 512 | 2560 | 1024 | warm | 61.408 | 600.064 | 145.14 | 8.79 | 0.1023 |
| 512 | 2560 | 1024 | evicted | 63.488 | 611.328 | 140.39 | 8.63 | 0.1039 |
| 2048 | 2560 | 1024 | warm | 233.44 | 2277.344 | 85.35 | 7.15 | 0.1025 |
| 2048 | 2560 | 1024 | evicted | 232.448 | 2304.0 | 85.71 | 7.07 | 0.1009 |
| 1 | 1024 | 2560 | warm | 18.4 | 63.456 | 285.33 | 22.59 | 0.29 |
| 1 | 1024 | 2560 | evicted | 24.576 | 94.208 | 213.62 | 15.21 | 0.2609 |
| 4 | 1024 | 2560 | warm | 10.24 | 69.632 | 514.8 | 20.89 | 0.1471 |
| 4 | 1024 | 2560 | evicted | 30.72 | 101.376 | 171.6 | 14.35 | 0.303 |
| 16 | 1024 | 2560 | warm | 10.24 | 90.112 | 523.2 | 17.1 | 0.1136 |
| 16 | 1024 | 2560 | evicted | 30.72 | 120.832 | 174.4 | 12.75 | 0.2542 |
| 128 | 1024 | 2560 | warm | 20.48 | 186.336 | 300.8 | 12.58 | 0.1099 |
| 128 | 1024 | 2560 | evicted | 24.576 | 192.512 | 250.67 | 12.17 | 0.1277 |
| 512 | 1024 | 2560 | warm | 65.536 | 563.168 | 136.0 | 9.05 | 0.1164 |
| 512 | 1024 | 2560 | evicted | 68.608 | 584.704 | 129.91 | 8.72 | 0.1173 |
| 2048 | 1024 | 2560 | warm | 233.472 | 2061.312 | 85.33 | 7.81 | 0.1133 |
| 2048 | 1024 | 2560 | evicted | 237.568 | 2093.056 | 83.86 | 7.7 | 0.1135 |

### Correctness

Job 7535 verified exact ternary reconstruction for each checkpoint projection, then tested all 168 matrices at M = 1, 8, and 129 with seeded FP16 inputs. The reference used FP32 activations and unpacked weights with TF32 disabled. Every output met |error| ≤ 0.001 + 0.001 × |reference|. Maximum absolute errors were 0.015434 for (1024, 1024), 0.015530 for (2560, 1024), and 0.026688 for (1024, 2560). A down-projection call captured on a non-default CUDA stream replayed correctly after changing its input.

The logit checks cover every vocabulary logit at every prompt position. Relative L2 is the norm of the difference divided by the dense-logit norm. Each model then ran its own 32-step greedy generation using its KV cache.

| Prompt | Max absolute logit error | Relative L2 | Identical generated IDs |
|---|---|---|---|
| Once upon a time, in a small village | 0.050781 | 0.001737 | 32/32 |
| The capital city of Switzerland is | 0.046875 | 0.001278 | 32/32 |
| def fibonacci(n):⏎    if n < 2:⏎ | 0.082031 | 0.001593 | 32/32 |

</details>
