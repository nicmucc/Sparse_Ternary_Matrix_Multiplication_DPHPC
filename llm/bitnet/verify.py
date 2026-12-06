"""Check the selected BitNet runtime against the native packed-checkpoint loader on the same GPU."""
import argparse
from unittest.mock import patch

import torch
import torch.nn.functional as F

from transformers.integrations.bitnet import ActQuant, AutoBitLinear

from bitnet import RUNTIMES, projection, chat_inputs, load_model, use_spr


def dense_rsr(layer, x):
    """Independent dense oracle for the upstream CUDA layer's rounding order."""
    if layer.rms_norm is not None:
        x = layer.rms_norm(x)
    y = F.linear(x.float(), layer.weight.float())
    return (y * layer.weight_scale.float()).to(x.dtype)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--runtime", choices=RUNTIMES, default="v9")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model, tokenizer = load_model(args.checkpoint, "hf")
    first = model.model.layers[0]

    # Exercise each projection shape, multiple token scales, a zero row, and a ragged tile.
    for ref in (first.self_attn.q_proj, first.self_attn.k_proj,
                first.mlp.up_proj, first.mlp.down_proj):
        spr = projection(ref, args.backend, args.runtime, "projection_check")
        sample = torch.randn(129, ref.in_features, device=model.device, dtype=torch.bfloat16)
        sample[0].zero_()
        sample[1] *= 0.01
        sample[-1] *= 100
        # M=1 decode (or one-token prefill), batched decode, and long prefill.
        for x in (sample[-1:].view(1, 1, -1), sample[:2].unsqueeze(1), sample):
            if args.runtime == "rsr":
                torch.testing.assert_close(spr(x), dense_rsr(ref, x), rtol=0.008, atol=0.0001)
            elif args.backend == "int8":
                # Bound is 6912*128, so this FP32 oracle sums integer codes exactly.
                xf = x.float()
                scale = 127 / xf.abs().amax(-1, keepdim=True).clamp_min(1e-5)
                codes = (xf * scale).round().clamp(-128, 127)
                dense_sum = F.linear(codes, ref.weight.float())
                integer_sum = spr.product(codes.to(torch.int8))
                torch.testing.assert_close(integer_sum, dense_sum.int(), rtol=0, atol=0)
                expected = (dense_sum / scale).to(x.dtype) * ref.weight_scale
                torch.testing.assert_close(spr(x), expected, rtol=0, atol=0)
            else:
                expected = F.linear(ActQuant.apply(x).float(), ref.weight.float())
                actual = spr.product(ActQuant.apply(x).float())
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0.005)
                torch.testing.assert_close(spr(x).float(), ref(x).float(), rtol=0.02, atol=0.02)
    print("Projection checks passed.", flush=True)

    def outputs(inputs):
        logits = model(**inputs, use_cache=False).logits.float()
        result = model.generate(**inputs, do_sample=False, min_new_tokens=12, max_new_tokens=12,
                                temperature=1.0, top_p=1.0, pad_token_id=tokenizer.eos_token_id,
                                use_cache=True)
        return logits, result[0, inputs.input_ids.size(1):]

    prompts = ("What is the capital of Switzerland?", "What is two plus three?")
    inputs = [chat_inputs(tokenizer, p, model.device) for p in prompts]
    reference = [outputs(i) for i in inputs]
    if args.runtime == "rsr":
        native = reference
        with patch.object(AutoBitLinear, "forward", dense_rsr):
            reference = [outputs(i) for i in inputs]
    use_spr(model, args.backend, args.runtime)
    for i, (prompt, batch, (ref_logits, ref_ids)) in enumerate(zip(prompts, inputs, reference, strict=True)):
        logits, ids = outputs(batch)
        if args.runtime == "rsr":
            hf_logits, hf_ids = native[i]
            hf_error = (logits - hf_logits).norm() / hf_logits.norm()
            diff = (ids != hf_ids).nonzero().flatten().tolist()
            print(f"RSR vs native HF: relative logit L2={hf_error.item():.5g}, "
                  f"first differing token={diff[0] if diff else None}")
            print("RSR vs dense upstream arithmetic:", end=" ")
        relative = ((logits - ref_logits).norm() / ref_logits.norm()).item()
        differences = (ids != ref_ids).nonzero().flatten().tolist()
        print(f"{prompt!r}  relative logit L2={relative:.5g}, "
              f"first differing token={differences[0] if differences else None}")
        print(tokenizer.decode(ids, skip_special_tokens=True), flush=True)
        # INT8 moves rounding points. Report its greedy divergence separately.
        if not relative < (0.01 if args.backend == "fp32" else 0.10):
            raise AssertionError("logit deviation exceeds smoke-test tolerance")
        if args.backend == "fp32" and differences:
            raise AssertionError("greedy continuation changed on a reference prompt")


if __name__ == "__main__":
    main()
