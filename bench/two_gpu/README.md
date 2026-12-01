# Two-GPU SPR and cuBLAS benchmark

From the repository root on the ETH student cluster, run

```sh
sbatch bench/two_gpu/run.sbatch
```

The job requests two GTX 1080 Ti GPUs on one node through the `dphpc_4gpu` account. The usual `dphpc` account allocated only one RTX 5060 Ti in our probe. The executable checks CUDA's device count and exits if fewer than two are visible. The job records the allocated GPU UUIDs, driver, CUDA compiler and PCIe topology in `results/gpu_2gpu/<job>/hardware.txt`.

From a node with two visible GPUs, this example runs a single shape. Choose the compute capability supported by your hardware and toolkit.

```sh
make build-two-gpu CUDA_ARCH=sm_61
build/release/gpu/bench_two_gpu 4096 4096 14336 0.99 4 4 9
```

The arguments are M, K, N, zero fraction, v8 width, v9 width and measured rounds. The executable prints CSV sample rows. The batch script adds a header, runs the full campaign and generates a summary.

## Execution

For the two-device row split, GPU 0 owns rows `[0, M/2)` and GPU 1 owns `[M/2, M)`, using integer division. Each computes `Y_local = X_local W` independently. The benchmark prepares W separately on each device before timing. Each GPU gets all of the compressed W metadata for SPR or all of the dense FP32 W for cuBLAS. SPR packs each local input in column-major order with the local row count as its leading dimension. The existing SGEMM wrapper uses row-major host buffers. Downloaded shards keep their global row offsets, so no numerical reduction is required.

In `main.cu`, `Shard` prepares weights and binds local buffers. `Method::run` selects each device and enqueues both operations before synchronizing either device. The standard single-GPU harness retains its synchronous `run` entry point through `spr::CudaLaunch`. The one-device controls process the full matrix on GPU 0 in the same allocation.

The driver measures two FP32 cuBLAS choices.

- **Row-sharded cuBLAS** uses one ordinary cuBLAS handle on each participating GPU. Input placement, row ownership, launch order and synchronization match SPR. This is the primary comparison for prepositioned data.
- **cuBLASXt** receives both logical device IDs and one SGEMM on the complete matrices. W, X and Y start on GPU 0. Xt controls tiling and work distribution. Any internal movement is inside its timed call. The measured number is specific to that starting layout and the default Xt settings.

## Measurements

Classic `spr.v8.cuda` uses 16-bit masks and supports k through 16. Unflipped `spr.v8.wide.cuda` and flipped `spr.v8.flipped.cuda` use the same wide implementation and slot format. Their comparison isolates the grid orientation. All three use the requested v8 width. The benchmark also runs v9 at that width when the requested v9 width differs.

All configurations use the same seed-42 matrices per case. Each receives three warm-ups, followed by nine measured rounds in reproducibly shuffled order. A host wall clock measures submission through completion on every participating GPU. Weight preparation, input packing, initial uploads, final downloads and reference checks are outside the interval.

The width pairs for v8/v9 are 5/6 at 50% zeros, 6/6 at 90%, and 4/4 at 99%. These choices come from the earlier RTX sweep. The campaign tests them on Pascal without doing a new width search.

`check.csv` records full-output checks for three small shapes, including odd M, ragged N, k=48/64 and all-zero weights. Every timed shape checks all columns for the first and last rows and both sides of the shard boundary against the repository's FP64 accumulation reference. `samples.csv` contains individual timings and maximum checked error. `summary.csv` gives the min, median, max and ratios. The speedup against cuBLAS equals its two-device time divided by the selected method's time. The scaling factor equals the same method's one-device time divided by its two-device time. The two v8 speedup columns compare against classic and unflipped wide v8 at the same width and device count, when measured.
