"""Paired, resumable FP32 synthetic benchmark of the native dispatcher and four GPU baselines."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

SHAPES = [(1024, 1024), (1024, 4096), (2560, 640), (2560, 2560),
          (2560, 6912), (4096, 4096), (4096, 14336)]
MS = [1, 2, 8, 16, 32, 33, 96, 128, 256, 512, 1024, 4096]
ZEROS = [0, 35, 50, 60, 70, 80, 90, 99]
SEED = 2401
BASELINES = {"rsrcore.ternary_v2_0.cuda": "RSR-core", "tcsc.merged.cuda": "TCSC",
             "lib.cublas.cuda": "cuBLAS", "lib.cusparse.cuda": "cuSPARSE"}


def write_csv(path, rows):
    writer = csv.DictWriter(path, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def plan(planner):
    cases = []
    for (k, n), z in itertools.product(SHAPES, ZEROS):
        lines = subprocess.check_output([planner, str(k), str(n), str(z / 100), str(SEED),
                                         *map(str, MS)], text=True)
        for m, zeros, measured, name, width in csv.reader(lines.splitlines()):
            cases.append(dict(case_id=f"K{k}_N{n}_M{m}_z{z:02d}", M=int(m), K=k, N=n,
                              target_zero_pct=z, zero_count=int(zeros), zero_fraction=float(measured),
                              seed=SEED, selected_kernel=name, selected_k=int(width)))
    random.Random(3919).shuffle(cases)
    return cases


def measure(binary, case, tmp):
    m, k, n = (case[x] for x in ("M", "K", "N"))
    spr = case["selected_kernel"]
    configs = [f"={spr}@{case['selected_k']}", "=rsrcore.ternary_v2_0.cuda@2",
               "=tcsc.merged.cuda", "=lib.cublas.cuda", "=lib.cusparse.cuda"]
    summary, samples = tmp / "summary.csv", tmp / "samples.csv"
    args = [binary, "--M", str(m), "--K", str(k), "--N", str(n), "--seed", str(SEED),
            "--s", str(case["target_zero_pct"] / 100), "--kernels", ",".join(configs),
            "--tag", case["case_id"], "--ref-rows", str(min(m, 4)), "--warmup", "3",
            "--rounds", "11", "--budget-ms", "400", "--out", summary, "--samples", samples]
    run = subprocess.run(args, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"{case['case_id']}: {run.returncode}\n{run.stdout}\n{run.stderr}")
    with summary.open() as f, samples.open() as g:
        rows = list(csv.DictReader(f))
        raw = list(csv.DictReader(g))
    names = set(BASELINES) | {spr}
    if len(rows) != 5 or {r["kernel"] for r in rows} != names:
        raise ValueError(f"Missing or duplicate method: {rows}")
    records = []
    for row in rows:
        name = row["kernel"]
        method = BASELINES.get(name, "SPR auto")
        series = [float(r["ms"]) for r in raw if r["kernel"] == name]
        if (row["ok"] != "1" or not 0 <= float(row["max_err"]) <= 0.002 * math.sqrt(k)
                or not 3 <= len(series) == int(row["rounds"]) <= 11
                or not all(math.isfinite(t) and t > 0 for t in series)):
            raise ValueError(f"{case['case_id']} failed validation: {row}, {series}")
        # Native summary uses the upper middle sample; retain it and also report the conventional median.
        if name in (spr, "rsrcore.ternary_v2_0.cuda"):
            expected_k = case["selected_k"] if name == spr else 2
            if row["param"] != f"k={expected_k}":
                raise ValueError(f"Unexpected width in {row}")
        records.append(dict(method=method, kernel=name, param=row["param"], ms=series,
                            prep_ms=float(row["prep_ms"]), native_median_ms=float(row["median_ms"]),
                            bytes=int(row["bytes"]), max_error=float(row["max_err"])))
    return records


def export(out, cases, key):
    summaries, samples = [], []
    for c in cases:
        with gzip.open(out / "raw" / (c["case_id"] + ".json.gz"), "rt") as f:
            item = json.load(f)
        if item["case"] != c or item["campaign_key"] != key:
            raise ValueError(f"Checkpoint mismatch: {c}")
        for r in item["measurements"]:
            base = dict(**c, job_id=item["job_id"], method=r["method"], kernel=r["kernel"], param=r["param"])
            times = r["ms"]
            q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
            summaries.append(dict(**base, rounds=len(times), median_ms=statistics.median(times),
                                  q1_ms=q1, q3_ms=q3, native_median_ms=r["native_median_ms"],
                                  prep_ms=r["prep_ms"], packed_bytes=r["bytes"], max_error=r["max_error"],
                                  verified_rows=min(c["M"], 4)))
            samples.extend(dict(**base, round=i, ms=t) for i, t in enumerate(times))
    with (out / "measurements.csv.tmp").open("w", newline="") as f:
        write_csv(f, summaries)
    with gzip.open(out / "samples.csv.gz.tmp", "wt", newline="") as f:
        write_csv(f, samples)
    (out / "measurements.csv.tmp").replace(out / "measurements.csv")
    (out / "samples.csv.gz.tmp").replace(out / "samples.csv.gz")
    return len(summaries), len(samples)


def main():
    binary, out = map(Path, sys.argv[1:3])
    planner = binary.parent / "choices"
    cases = plan(planner)
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    key = hashlib.sha256()
    for p in (binary, planner, Path(__file__)):
        key.update(p.read_bytes())
    key = key.hexdigest()
    with (out / "metadata" / "design.csv").open("w", newline="") as f:
        write_csv(f, cases)
    print(f"{len(cases)} paired cases; campaign {key}", flush=True)
    def progress(completed, samples):
        data = dict(job_id=job, completed_cases=completed, total_cases=len(cases),
                    verified_measurements=5 * completed, timing_samples=samples,
                    state="complete" if completed == len(cases) else "running")
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(out / "status.json")

    progress(0, 0)
    for i, c in enumerate(cases, 1):
        dest = raw / (c["case_id"] + ".json.gz")
        if not dest.exists():
            with tempfile.TemporaryDirectory() as temp:
                records = measure(binary, c, Path(temp))
            with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
                json.dump(dict(case=c, job_id=job, campaign_key=key, measurements=records), f)
            dest.with_suffix(".tmp").replace(dest)
        else:
            with gzip.open(dest, "rt") as f:
                if json.load(f)["campaign_key"] != key:
                    raise ValueError(f"Refusing incompatible checkpoint {dest}")
        if i == 1 or i % 10 == 0 or i == len(cases):
            n, samples = export(out, cases[:i], key)
            progress(i, samples)
            print(f"{i}/{len(cases)} cases, {n} verified measurements, {samples} timing samples.", flush=True)


if __name__ == "__main__":
    main()
