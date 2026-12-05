import json

import torch
import torch.nn.functional as F

from model import load_models, projections

PROMPTS = (
    "Once upon a time, in a small village",
    "The capital city of Switzerland is",
    "def fibonacci(n):\n    if n < 2:\n",
)


@torch.inference_mode()
def main():
    torch.manual_seed(17)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    dense, spr, tokenizer = load_models()

    worst = {}
    for (path, parent, name), (_, other, _) in zip(
        projections(dense), projections(spr), strict=True
    ):
        proj = getattr(other, name)
        w = getattr(parent, name).weight
        shape = str(tuple(w.shape))

        for m in (1, 8, 129):
            x = torch.randn(m, w.shape[1], device="cuda", dtype=torch.float16)
            ref = F.linear(x.float(), w.float())
            got = proj(x).float()
            err = (got - ref).abs()

            torch.testing.assert_close(
                got, ref, atol=0.001, rtol=0.001,
                msg=lambda detail: f"{path} M={m}: {detail}",
            )
            worst[shape] = max(worst.get(shape, 0), err.max().item())

    print("168 projections, max absolute FP32-reference error by (N,K)", worst, flush=True)

    layer = spr.model.layers[0].mlp.down_proj
    x = torch.randn(5, layer.in_features, dtype=torch.float16, device="cuda")

    side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        y = layer(x)

    x.neg_()
    graph.replay()

    torch.testing.assert_close(
        y.float(),
        F.linear(x.float(), dense.model.layers[0].mlp.down_proj.weight.float()),
        atol=0.001,
        rtol=0.001,
    )
    print("Non-default stream capture and changed-input replay passed", flush=True)

    passed = True
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        ref = dense(ids).logits.float()
        got = spr(ids).logits.float()

        delta = got - ref
        max_abs = delta.abs().max().item()
        rel_l2 = (delta.norm() / ref.norm()).item()

        settings = dict(
            do_sample=False,
            min_new_tokens=32,
            max_new_tokens=32,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        a, b = [
            m.generate(ids, attention_mask=torch.ones_like(ids), **settings)[0, ids.size(1):]
            for m in (dense, spr)
        ]
        mismatch = (a != b).nonzero().flatten().tolist()

        print(
            json.dumps(dict(
                prompt=prompt,
                max_abs=max_abs,
                rel_l2=rel_l2,
                generated=a.numel(),
                spr_continuation=tokenizer.decode(b.tolist(), skip_special_tokens=True),
                first_difference=mismatch[0] if mismatch else None,
            )),
            flush=True,
        )
        passed &= max_abs < 0.16 and rel_l2 < 0.005 and not mismatch

    if not passed:
        raise AssertionError("Logit or greedy-generation comparison failed")


if __name__ == "__main__":
    main()
