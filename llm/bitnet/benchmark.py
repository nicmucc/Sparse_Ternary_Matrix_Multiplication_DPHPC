"""Compare hybrid BitNet against v9 or upstream RSR-core on prefill and batch-one decode."""
import argparse
import statistics
import time

import torch

from bitnet import SPRBitLinear, chat_inputs, load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--against", choices=("v9", "rsr"), default="v9")
    parser.add_argument("--checkpoint")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--prompt", default="Explain in simple terms why the sky looks blue.")
    args = parser.parse_args()
    if min(args.steps, args.pairs) < 1:
        parser.error("--steps and --pairs must be positive")
    if args.against == "rsr" and args.backend != "fp32":
        parser.error("upstream CUDA RSR-core requires --backend fp32")
    hybrid_model, tokenizer = load_model(args.checkpoint, args.backend, "hybrid")
    layers = [m for m in hybrid_model.modules() if isinstance(m, SPRBitLinear)]
    extra = sum(m.vm_slots.nbytes + m.vm_blocks.nbytes for m in layers)
    control = (load_model(args.checkpoint, args.backend, "rsr")[0]
               if args.against == "rsr" else hybrid_model)
    inputs = chat_inputs(tokenizer, args.prompt, hybrid_model.device)
    print(f"{torch.cuda.get_device_name()}  {args.backend}  prompt={inputs.input_ids.size(1)} "
          f"tokens  decode={args.steps} steps  extra hybrid metadata={extra} bytes", flush=True)
    runtimes = (args.against, "hybrid")
    samples = {r: [] for r in runtimes}
    for pair in range(args.pairs + 1):
        for runtime in (runtimes if pair % 2 == 0 else reversed(runtimes)):
            model = hybrid_model if runtime == "hybrid" else control
            if args.against == "v9":
                for m in layers:
                    m.runtime = runtime
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = model(**inputs, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            prefilled = time.perf_counter()
            for _ in range(args.steps):
                out = model(token, past_key_values=out.past_key_values, use_cache=True,
                            logits_to_keep=1)
                token = out.logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - prefilled
            del out
            if pair:  # First pair warms both execution paths.
                prefill_ms = (prefilled - start) * 1000
                decode_ms = elapsed * 1000 / args.steps
                samples[runtime].append((prefill_ms, decode_ms))
                print(f"pair={pair} {runtime} prefill_ms={prefill_ms:.3f} "
                      f"decode_ms_per_token={decode_ms:.3f}", flush=True)
    for i, metric in enumerate(("prefill", "decode")):
        baseline, hybrid = (statistics.median(pair[i] for pair in samples[r]) for r in runtimes)
        unit = "ms" if metric == "prefill" else "ms/token"
        print(f"median {metric}: {args.against}={baseline:.3f} {unit}, hybrid={hybrid:.3f} {unit}, "
              f"speedup={baseline/hybrid:.3f}x")


if __name__ == "__main__":
    main()
