# Synthetic ternary GPU benchmarks

The [RTX 5060 Ti campaign](runs/rtx5060ti-synthetic-30a16b9) compares the SPR runtime dispatcher with RSR-core CUDA v2.0, merged TCSC, cuBLAS FP32 SGEMM and cuSPARSE CSR SpMM. The unit of comparison is one GPU call computing `Y[M,N] = X[M,K] W[K,N]` with resident inputs. All five methods see the same matrices.

## Reports

- [Complete benchmark report](runs/rtx5060ti-synthetic-30a16b9/SPR_complete.pdf) — all 672 cases, 3,360 method medians, per-shape performance maps, and all individual timings embedded as a compressed CSV.
- [Selected performance highlights](runs/rtx5060ti-synthetic-30a16b9/SPR_highlights.pdf) — five selected slices, including their losing points, with the matching numerical tables.
- [Standalone figures](runs/rtx5060ti-synthetic-30a16b9/plots) — each highlight as a vector PDF and a presentation PNG.

## Results

| File | Contents |
|---|---|
| [Campaign status](runs/rtx5060ti-synthetic-30a16b9/status.json) | Completed workloads, verified measurements and sample count. Tables refresh after the first case, every ten cases, and at completion. |
| [Measurements](runs/rtx5060ti-synthetic-30a16b9/measurements.csv) | One row per workload and method. Includes target and measured sparsity, selected kernel and width, conventional median and quartiles in ms, preparation time, kernel-reported bytes and verification error. |
| [Timing samples](runs/rtx5060ti-synthetic-30a16b9/samples.csv.gz) | One row per method and timing round. Join on `case_id` and `method`; the target density and realized density are recorded separately. |
| [Workload manifest](runs/rtx5060ti-synthetic-30a16b9/metadata/design.csv) | All planned cases in execution order, including exact zero count and selected SPR route. |
| [Metadata](runs/rtx5060ti-synthetic-30a16b9/metadata) | GPU identity and driver, CPU/compiler details, executable checksum, kernel registry and campaign scripts used. |
| [Raw checkpoints](runs/rtx5060ti-synthetic-30a16b9/raw) | One atomically published compressed JSON file per verified case. Retains original samples, summary and job ID for recovery. |
| [Smoke results](runs/smoke/smoke.csv) | Four cases using the native `--kernels auto` command and the four baselines, including the maximum M/K/N combination. Single-round smoke times are for validation only. |

## Workload and timing

- Source revision: `30a16b9ce2a32808a42c0f0d7c38aada3e4daa9d`. One RTX 5060 Ti, CUDA 12.9, architecture `sm_120`. The sweep uses a build of this revision isolated from the working tree.
- **672 workloads** cross 12 values of M, seven (K,N) pairs and eight IID ternary zero fractions. There are five measurements per case, or 3,360 when complete.
- **M:** 1, 2, 8, 16, 32, 33, 96, 128, 256, 512, 1024, 4096.
- **(K,N):** (1024,1024), (1024,4096), (2560,640), (2560,2560), (2560,6912), (4096,4096), (4096,14336).
- **Target zeros:** 0%, 35%, 50%, 60%, 70%, 80%, 90%, 99%. Nonzero signs are equiprobable. One matrix realization per weight shape and zero fraction is reused across M. X uses seed 2401, W uses seed 2402. Repeated rounds measure latency variability on those same inputs.
- The [route planner](suite/choices.cpp) uses the repo's own weight generator and `select_gpu_spr` on the exact zero count. The native driver times the resolved version and width interleaved with all four baselines. This permits paired runs even though the driver's standalone `auto` option accepts no peers. The lookup and sparsity scan are outside timing.
- RSR-core uses fixed `k=2`, the published upstream CUDA width for the listed shapes in its tuning table and the same control for the other shapes. This campaign does not retune RSR. Its native adapter launches one GEMV per input row. TCSC uses its GEMV at M=1 and tiled SpMM for multiple rows. The NVIDIA baselines use the repo's default FP32 library settings.
- Each method is checked against double-accumulated reference results over all N columns of the first min(M,4) rows. The campaign accepts a case only if all five methods pass and produce finite positive timings.
- Per configuration: three warmups, then 3–11 synchronized wall-time samples under the native driver's 400 ms budget. The driver rotates method order between rounds. Cases are shuffled deterministically. Timing includes submission and synchronization. Packing, binding/layout conversion, copies to/from the GPU and verification are outside the timed call. The single preparation measurement is informational and can include initialization.
- For speedup over a baseline, divide its median by SPR's median for the **same case_id**. Prep time and kernel-reported bytes are separate fields. The latter has kernel-specific semantics and does not measure DRAM traffic or peak device memory.

## Reproduction

From the repository root on this cluster, use a fresh output directory for an independent run:

```bash
out=bench_results/runs/reproduction
mkdir -p "$out" bench_results/runs
sbatch bench_results/suite/run.sbatch full "$out" 30a16b9ce2a32808a42c0f0d7c38aada3e4daa9d
```

To resume an interrupted run with identical code and binaries, pass its existing output directory. The runner validates the campaign fingerprint before reusing a case. Slurm stdout/stderr is captured in `runs/slurm-JOBID.log`.
