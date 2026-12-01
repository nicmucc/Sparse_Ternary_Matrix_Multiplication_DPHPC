"""Aggregate a completed run. Speedups >1 mean the named SPR method is faster."""
import csv
import statistics
import sys
from collections import defaultdict

groups = defaultdict(lambda: defaultdict(list))
with open(sys.argv[1], newline="") as samples:
    for row in csv.DictReader(samples):
        case = tuple(row[key] for key in ("M", "K", "N", "s"))
        method = (row["kernel"], int(row["devices"]), int(row["k"]))
        groups[case][method].append(float(row["ms"]))

writer = csv.writer(sys.stdout)
writer.writerow(["M", "K", "N", "s", "method", "devices", "k", "samples",
                 "min_ms", "median_ms", "max_ms", "speedup_vs_1gpu_same",
                 "speedup_vs_2gpu_sharded_blas", "speedup_vs_xt",
                 "speedup_vs_classic_v8_same_k", "speedup_vs_unflipped_wide_same_k"])
for case, methods in groups.items():
    medians = {key: statistics.median(times) for key, times in methods.items()}
    blas = medians["lib.cublas.cuda", 2, 0]
    xt = medians["lib.cublasxt.cuda", 2, 0]
    for (name, devices, k), times in methods.items():
        median = medians[name, devices, k]
        single = medians.get((name, 1, k))
        classic = medians.get(("spr.v8.cuda", devices, k))
        wide = medians.get(("spr.v8.wide.cuda", devices, k))
        writer.writerow([*case, name, devices, k, len(times), f"{min(times):.5f}",
                         f"{median:.5f}", f"{max(times):.5f}",
                         f"{single / median:.4f}" if single is not None else "",
                         f"{blas / median:.4f}", f"{xt / median:.4f}",
                         f"{classic / median:.4f}" if classic is not None else "",
                         f"{wide / median:.4f}" if wide is not None else ""])
