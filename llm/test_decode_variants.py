import argparse
import json
import os
import statistics
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb

from benchmark import gpu_time
from model import extension, load_models, projections
from overnight import inputs


def report(kind, **values):
    print(json.dumps(dict(kind=kind, **values)), flush=True)


def warp_call(buffers, sizes, scales):
    n = sum(sizes)
    end0 = sizes[0]
    end1 = sum(sizes[:2])
    args = (*buffers, n, end0, end1, *(scales + [scales[-1]] * (3 - len(scales))))
    op = extension().decode
    return lambda x: op(x, *args)


def packed_call(layer):
    return warp_call((layer.blocks, layer.slots, layer.rows), [layer.out_features], [layer.gamma])


def attention_forward(attn, project):
    def forward(hidden_states, position_embeddings, attention_mask, past_key_value=None,
                cache_position=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
        q, k, v = (part.view(shape).transpose(1, 2) for part in project(hidden_states))
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, attn.layer_idx,
                                         dict(cos=cos, sin=sin, cache_position=cache_position))
        y, weights = ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation](
            attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling, **kwargs)
        return attn.o_proj(y.reshape(*hidden_states.shape[:-1], -1).contiguous()), weights
    return forward


def mlp_forward(mlp, project):
    def forward(x):
        gate, up = project(x)
        return mlp.down_proj(mlp.act_fn(gate) * up)
    return forward


def group_calls(dense, spr):
    sizes = [p.out_features for p in dense]
    joined = torch.cat([p.weight for p in dense])
    ternary = joined.sign().to(device="cpu", dtype=torch.int8).t().contiguous()
    buffers = [b.cuda() for b in extension().pack(ternary)]
    fused = warp_call(buffers, sizes, [p.gamma for p in spr])
    warp = [packed_call(p) for p in spr]
    return {
        "dense": lambda x: tuple(p(x) for p in dense),
        "dense_fused": lambda x: F.linear(x, joined).split(sizes, dim=-1),
        "spr": lambda x: tuple(p(x) for p in spr),
        "warp": lambda x: tuple(op(x) for op in warp),
        "warp_fused": lambda x: fused(x).split(sizes, dim=-1),
    }


def decode_activations(dense, prompt):
    prefix = dense(prompt, use_cache=True, logits_to_keep=1)
    acts = {}
    with ExitStack() as hooks:
        for name, parent, key in projections(dense):
            def capture(module, args, name=name):
                acts[name] = args[0].detach()
            hooks.callback(getattr(parent, key).register_forward_pre_hook(capture).remove)
        dense(prefix.logits[:, -1].argmax(-1, keepdim=True),
              past_key_values=prefix.past_key_values, use_cache=True, logits_to_keep=1)
    return acts


def check_outputs(ys, refs):
    for y, ref in zip(ys, refs, strict=True):
        torch.testing.assert_close(y.float(), ref, rtol=0.001, atol=0.001)


def microbench(name, ops, x, evict):
    for cache, buffer in (("warm", None), ("evicted", evict)):
        for label, op in ops.items():
            us = gpu_time(lambda: op(x), buffer)
            report("projection", name=name, method=label, cache=cache, us=us)


def variants(dense, spr, acts):
    plans = {k: [] for k in ("dense_fused", "warp", "warp_fused")}
    evict = torch.zeros(4 * torch.cuda.get_device_properties(0).L2_cache_size,
                        device="cuda", dtype=torch.uint8)
    for (name, parent, key), (_, other, _) in zip(projections(dense), projections(spr), strict=True):
        p, q = getattr(parent, key), getattr(other, key)
        x = acts[name]
        op = packed_call(q)
        ref = F.linear(x.float(), p.weight.float())
        check_outputs((op(x),), (ref,))
        plans["warp"].append((q, op))
        if key in ("o_proj", "down_proj"):
            plans["warp_fused"].append((q, op))
        if name in ("0.self_attn.k_proj", "12.mlp.gate_proj"):
            microbench(name, dict(dense=p, spr=q, warp=op), x, evict)

    for i, (d, s) in enumerate(zip(dense.model.layers, spr.model.layers, strict=True)):
        for group, keys, forward in (
            ("self_attn", ("q_proj", "k_proj", "v_proj"), attention_forward),
            ("mlp", ("gate_proj", "up_proj"), mlp_forward),
        ):
            dp, sp = getattr(d, group), getattr(s, group)
            layers = [getattr(dp, key) for key in keys]
            ops = group_calls(layers, [getattr(sp, key) for key in keys])
            x = acts[f"{i}.{group}.{keys[0]}"]
            refs = [F.linear(x.float(), layer.weight.float()) for layer in layers]
            for op in ops.values():
                check_outputs(op(x), refs)
            if i in (0, 12):
                microbench(f"{i}.{group}.{' + '.join(keys)}", ops, x, evict)
            plans["dense_fused"].append((dp, forward(dp, ops["dense_fused"])))
            plans["warp_fused"].append((sp, forward(sp, ops["warp_fused"])))
    return plans


def trial(prefill, decode, plan, prompt):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = prefill(prompt, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    prefill_ms = 1000 * (time.perf_counter() - start)
    tokens = [token]
    with ExitStack() as overrides:
        for module, fn in plan:
            overrides.enter_context(patch.object(module, "forward", fn))
        start = time.perf_counter()
        for _ in range(64):
            result = decode(token, past_key_values=result.past_key_values,
                            use_cache=True, logits_to_keep=1)
            token = result.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(token)
        torch.cuda.synchronize()
        decode_ms = 1000 * (time.perf_counter() - start) / 64
    return torch.cat(tokens, dim=1), (prefill_ms, decode_ms, prefill_ms + 64 * decode_ms)


def model_tests(prompt, cases):
    ref, _ = trial(*cases["dense"], prompt)
    valid = {}
    records = {name: [] for name in cases}
    for name, args in cases.items():
        tokens, _ = trial(*args, prompt)
        mismatches = (tokens != ref).nonzero()
        valid[name] = not mismatches.numel()
        report("tokens", length=prompt.shape[1], method=name, passed=valid[name],
               first_difference=None if valid[name] else mismatches[0, 1].item())
    names = list(cases)
    for pair in range(8):
        shift = (pair // 2) % len(names)
        order = names[shift:] + names[:shift]
        for name in (order if pair % 2 == 0 else reversed(order)):
            tokens, times = trial(*cases[name], prompt)
            valid[name] &= torch.equal(tokens, ref)
            records[name].append(times)
            report("trial", length=prompt.shape[1], pair=pair, method=name,
                   ttft_ms=times[0], decode_ms=times[1], total_ms=times[2])
    for name, values in records.items():
        ratios = [statistics.median(d[j] / v[j] for d, v in zip(records["dense"], values))
                  for j in range(3)]
        report("summary", length=prompt.shape[1], method=name, tokens_match=valid[name],
               median_ms=[statistics.median(col) for col in zip(*values)],
               paired_speedups=ratios if valid[name] else None)


def storage_bytes(model):
    return sum(t.nbytes for t in (*model.parameters(), *model.buffers()))


@torch.inference_mode()
def main(size):
    torch.manual_seed(17)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dense, spr, tokenizer = load_models()
    props = torch.cuda.get_device_properties(0)
    report("setup", size=size, gpu=props.name, torch=str(torch.__version__),
           checkpoint=os.environ["TRILM_CHECKPOINT"], width=os.environ.get("TRILM_WIDTH", "4"))
    packed_bytes = sum(b.nbytes for _, parent, key in projections(spr)
                       for b in getattr(parent, key).buffers())
    report("model_bytes", dense=storage_bytes(dense), spr=storage_bytes(spr),
           hybrid_shared_backbone=storage_bytes(dense) + packed_bytes,
           two_loaded_models=storage_bytes(dense) + storage_bytes(spr))
    cases = {"dense": (dense, dense, []), "spr": (spr, spr, []), "hybrid": (dense, spr, [])}
    if size == "830M":
        acts = decode_activations(dense, inputs(tokenizer, 1, 128))
        plans = variants(dense, spr, acts)
        del acts
        for name, plan in plans.items():
            cases[name] = (dense, dense if name == "dense_fused" else spr, plan)
    for length in (128, 512):
        model_tests(inputs(tokenizer, 1, length), cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["390M", "830M"])
    main(parser.parse_args().size)
