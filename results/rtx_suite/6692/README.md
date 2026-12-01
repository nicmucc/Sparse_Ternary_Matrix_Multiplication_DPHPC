# Single-GPU SPR benchmark on the RTX 5060 Ti

[Vector PDF report](RTX_5060_Ti_benchmark.pdf) · [Performance table](performance.csv) · [Raw held-out samples](samples.csv.gz) · [Fine crossover measurements](crossover_detail.csv)

The primary grid contains 378 matched workloads. It crosses nine previously studied weight shapes, seven M values from 1 to 100,000, and zero fractions of 50%, 60%, 70%, 80%, 90% and 99%. Among 1,512 requested method results, 1,506 passed the sampled FP64 reference. In the six remaining cases v2 exhausted device memory at every supported width. All six have M=100,000, K=4096 and N=14336.

- At M of 4,096, 16,384 and 100,000, cuBLAS had the lowest median across every weight shape at each tested sparsity through 90%. Flipped v8 had the lowest median on all 27 corresponding cases at 99% zeros.
- With one input row, an SPR method led on 30 of 54 workloads. The first sustained measured win depended on the weight shape and ranged from 50% to 90% zeros.
- The separate 12-workload fine sweep examined flipped v8 at M=4096 and 100000 for K=4096 and N=14336. In both cases the first sustained measured win lay between 92% and 94% zeros. At 94% the measured speedups were 1.23× and 1.04×, respectively. At 99% the repeated endpoints gave 6.45× and 5.21×.

The primary grid contains 17,466 timed calls. The focused sweep contributes 168 additional timed calls. Each method used one RTX 5060 Ti. Jobs 6692 and 6693 used different cards of the same model on studgpu-node01. The primary grid uses the first card for the four recent v8 families and the second for the five historical families. Both members of each speedup ratio ran on the same physical card. The focused sweep used the second card for all six zero fractions, including new endpoint measurements.

The elapsed times measure synchronized steady-state inference with resident data on seeded IID ternary weights. At M=16,384 and 100,000 the SPR width was transferred from M=4,096, with a first-feasible fallback for v2 scratch allocation. The performance table includes the actual width and GPU UUID. The report gives the full protocol on its final page. See the [reproduction instructions](../../../bench/rtx_suite/README.md).
