# Final SPR dispatcher against GPU baselines

Slurm job `10864` runs the committed dispatcher at `f714ac5aa2984ba528c4ad91f472eb44b34da206` on one NVIDIA GeForce RTX 5060 Ti with CUDA 12.9 (`sm_120`). The [original campaign](../rtx5060ti-synthetic-30a16b9) uses the same workload identifiers, seeds, baselines, and timing protocol.

## Reports

- [Complete results](SPR_complete.pdf) — 55 pages covering all 672 workloads, all five methods, comparison with the earlier campaign, and embedded raw timing data.
- [Selected results](SPR_highlights.pdf) — five figures and matching numerical tables covering 42 unique workloads.
- [Standalone figures](plots/) — the same five figures in vector PDF and PNG formats.

The final dispatcher won 329 of 672 workloads outright. At 90% zeros it won all 21 workloads with M of 512, 1024, or 4096. At the largest tested shape it beat the fastest baseline by 1.47× at 90% zeros and trailed cuBLAS at 50% zeros (41.35 ms versus 28.08 ms).

## Sweep design

| Sweep dimension | Values |
|---|---|
| M | 1, 2, 8, 16, 32, 33, 96, 128, 256, 512, 1024, 4096 |
| Weight shape (K, N) | (1024, 1024), (1024, 4096), (2560, 640), (2560, 2560), (2560, 6912), (4096, 4096), (4096, 14336) |
| Target zero weights | 0%, 35%, 50%, 60%, 70%, 80%, 90%, 99% |

Each of the 672 workloads compares SPR auto, RSR-core ternary v2.0 (k=2), merged TCSC, cuBLAS FP32 SGEMM, and cuSPARSE CSR SpMM. The planner evaluates the dispatcher on the realized zero fraction of W. All five implementations run interleaved with identical synthetic X and W (seeds 2401 and 2402). The native driver performs three warmups and 3–11 timed rounds. The timed operation is one synchronized multiplication with resident data. Setup, packing, transfers, and result verification are outside timing. Each method is checked against double-accumulated reference results on every output column of the first min(M,4) rows.

| Output | Contents |
|---|---|
| `status.json` | Verified workloads and timing sample counts. Updates after the first workload, every ten workloads, and on completion. |
| `measurements.csv` | One row per workload and method. Includes kernel, width, median, quartiles, preparation time, packed bytes and verification error. Full run target: 3,360 rows. |
| `samples.csv.gz` | Individual timing rounds. |
| `metadata/design.csv` | Planned workloads, realized sparsities and final dispatcher choices. |
| `metadata/`, `logs/`, `raw/` | Build and hardware records, Slurm log, and verified per-case checkpoints. |

For the historical comparison, join on `case_id` and `method`. For speedup against a baseline in this run, divide the baseline median by the SPR auto median for the same `case_id`.


To regenerate both reports and the figures from the repository root:

```sh
python3 bench_results/suite/report.py bench_results/runs/rtx5060ti-synthetic-f714ac5 --compare bench_results/runs/rtx5060ti-synthetic-30a16b9
```
