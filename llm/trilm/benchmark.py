import csv
import os
import statistics
import subprocess
import sys
import time

import torch
import transformers

from model import REVISION, load_models


def gpu_time(fn, evict=None):
    samples = []
    for _ in range(10):
        fn()

    for _ in range(31):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        torch.cuda._sleep(4_000_000)
        if evict is not None:
            evict.add_(1)

        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)

    return statistics.median(samples)


def end_to_end(model, prompt, decode_steps=64):
    batch, length = prompt.shape
    prefill_rates, decode_rates = [], []

    for rep in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model(prompt, use_cache=True, logits_to_keep=1)
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        prefilled = time.perf_counter()

        for _ in range(decode_steps):
            result = model(
                token,
                past_key_values=result.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            token = result.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        end = time.perf_counter()

        if rep:
            prefill_rates.append(batch * length / (prefilled - start))
            decode_rates.append(batch * decode_steps / (end - prefilled))

    return statistics.median(prefill_rates), statistics.median(decode_rates)


@torch.inference_mode()
def main():
    torch.manual_seed(17)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    baseline, candidate, _ = load_models()
    props = torch.cuda.get_device_properties(0)
    l2 = props.L2_cache_size

    print(
        f"# {props.name}, sm_{props.major}{props.minor}, L2={l2}, torch={torch.__version__}, "
        f"CUDA={torch.version.cuda}, transformers={transformers.__version__}, rev={REVISION}, "
        f"job={os.getenv('SLURM_JOB_ID')}, eager SDPA, FP16, "
        f"KW={os.getenv('TRILM_WIDTH', '4')}, flipped={os.getenv('TRILM_FLIPPED', '0')}"
    )
    print(
        "# driver",
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,uuid", "--format=csv,noheader"],
            text=True,
        ).strip(),
    )
    print(
        "# median of 31 CUDA-event samples after 10 warmups; "
        "4M GPU-cycle submission delay outside timing; eviction sweeps 4x L2 before each timed call"
    )
    print(
        "# GB/s counts packed or dense weights plus one logical FP16 input and output; "
        "copies included in time"
    )

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow([
        "M", "N", "K", "cache", "dense_us", "spr_us", "dense_GBps", "spr_GBps", "speedup",
    ])
    eviction = torch.zeros(4 * l2, device="cuda", dtype=torch.uint8)

    for group, name in (("self_attn", "q_proj"), ("mlp", "gate_proj"), ("mlp", "down_proj")):
        dense, spr = [
            getattr(getattr(m.model.layers[0], group), name) for m in (baseline, candidate)
        ]
        n, k = dense.weight.shape
        weight_bytes = [dense.weight.nbytes, sum(buf.nbytes for buf in spr.buffers())]

        for m in (1, 4, 16, 128, 512, 2048):
            x = torch.randn(m, k, dtype=torch.float16, device="cuda")
            for cache, flush in (("warm", None), ("evicted", eviction)):
                a, b = [gpu_time(lambda: layer(x), flush) for layer in (dense, spr)]
                abw, bbw = [
                    (z + 2 * m * (k + n)) / (us * 1000)
                    for z, us in zip(weight_bytes, (a, b), strict=True)
                ]
                out.writerow([
                    m, n, k, cache, round(a, 3), round(b, 3),
                    round(abw, 2), round(bbw, 2), round(a / b, 4),
                ])
        sys.stdout.flush()

    print(
        "# full model including FP16 LM head, median of 5 wall-clock trials after 1 warmup, "
        "64 cached greedy decode steps after prefill; input IDs resident on GPU"
    )
    out.writerow(["batch", "prompt_tokens", "model", "prefill_tokens_s", "decode_tokens_s"])

    for batch, length in ((1, 128), (4, 128), (1, 512)):
        prompt = torch.randint(1, baseline.config.vocab_size, (batch, length), device="cuda")
        for name, model in (("dense", baseline), ("spr", candidate)):
            prefill, decode = end_to_end(model, prompt)
            out.writerow([batch, length, name, round(prefill, 2), round(decode, 2)])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
