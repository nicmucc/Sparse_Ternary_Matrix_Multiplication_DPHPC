"""Compare v9-only and hybrid batch-one decode with the same BitNet model resident."""
import argparse
import statistics
import time

import torch

from bitnet import SPRBitLinear, chat_inputs, load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--checkpoint")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--prompt", default="Explain in simple terms why the sky looks blue.")
    args = parser.parse_args()
    if min(args.steps, args.pairs) < 1:
        parser.error("--steps and --pairs must be positive")
    model, tokenizer = load_model(args.checkpoint, args.backend, "hybrid")
    layers = [m for m in model.modules() if isinstance(m, SPRBitLinear)]
    extra = sum(m.vm_slots.nbytes + m.vm_blocks.nbytes for m in layers)
    inputs = chat_inputs(tokenizer, args.prompt, model.device)
    # Reuse exactly the same weights and addresses. The v9 control ignores v11 metadata.
    print(f"{torch.cuda.get_device_name()}  {args.backend}  prompt={inputs.input_ids.size(1)} "
          f"tokens  decode={args.steps} steps  extra hybrid metadata={extra} bytes", flush=True)
    samples = {"v9": [], "hybrid": []}
    for pair in range(args.pairs + 1):
        for runtime in (("v9", "hybrid") if pair % 2 == 0 else ("hybrid", "v9")):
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
                samples[runtime].append(decode_ms)
                print(f"pair={pair} {runtime} prefill_ms={prefill_ms:.3f} "
                      f"decode_ms_per_token={decode_ms:.3f}", flush=True)
    v9, hybrid = (statistics.median(samples[r]) for r in ("v9", "hybrid"))
    print(f"median decode: v9={v9:.3f} ms/token, hybrid={hybrid:.3f} ms/token, "
          f"speedup={v9/hybrid:.3f}x")


if __name__ == "__main__":
    main()
