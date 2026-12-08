"""Run Microsoft's packed BitNet b1.58 2B4T with native BitLinear, SPR v9/v11, or upstream CUDA RSR-core."""
import argparse
import os
import sys
from functools import cache
from pathlib import Path

import torch
from torch import nn
from torch.utils.cpp_extension import load
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.bitnet import ActQuant, AutoBitLinear

MODEL = "microsoft/bitnet-b1.58-2B-4T"
REVISION = "04c3b9ad9361b824064a1f25ea60a8be9599b127"
RUNTIMES = ("v9", "hybrid", "rsr")
BACKENDS = ("fp32", "int8", "hf")


@cache
def extension():
    here = Path(__file__).resolve().parent
    return load("bitnet_spr_v9", [str(here / "bitnet_v9.cu")],
                extra_include_paths=[str(here.parents[1] / "include")],
                extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


class SPRBitLinear(nn.Module):
    def __init__(self, layer, backend, runtime="v9"):
        super().__init__()
        if backend not in ("fp32", "int8") or layer.online_quant or layer.bias is not None:
            raise ValueError("expected an offline, bias-free BitNet projection")
        if runtime not in ("v9", "hybrid"):
            raise ValueError(f"unknown SPR runtime: {runtime}")
        self.runtime = runtime
        self.backend = backend
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.rms_norm = layer.rms_norm
        self.register_buffer("weight_scale", layer.weight_scale.detach())
        w = layer.weight.detach()
        signs = w.to(torch.int8)
        if w.shape != (self.out_features, self.in_features) or not torch.equal(w, signs) or (
            signs.min().item() < -1 or signs.max().item() > 1
        ):
            raise ValueError("expected unpacked ternary weights from the BitNet loader")
        op = extension()
        hybrid = runtime == "hybrid"
        buffers = op.pack(signs.t().contiguous().cpu(), hybrid)
        names = ("blocks", "slots", "rows") + (("vm_blocks", "vm_slots", "vm_rows") if hybrid else ())
        for name, buf in zip(names, buffers, strict=True):
            self.register_buffer(name, buf.to(w.device))
        self.linear = op.linear
        self.gemv = op.gemv

    def product(self, values):
        if self.runtime == "hybrid" and values.numel() == self.in_features:
            return self.gemv(values, self.vm_blocks, self.vm_slots, self.vm_rows,
                             self.in_features, self.out_features)
        return self.linear(values, self.blocks, self.slots, self.rows,
                           self.in_features, self.out_features)

    def forward(self, x):
        if self.rms_norm is not None:
            x = self.rms_norm(x)
        dtype = x.dtype
        if self.backend == "fp32":
            # Native ActQuant rounds, dequantizes and casts back to the layer dtype.
            values = ActQuant.apply(x).float()
        else:
            # Same per-token code selection; defer dequantization until after the sum.
            xf = x.float()
            scale = 127 / xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
            values = (xf * scale).round().clamp(-128, 127).to(torch.int8)
        y = self.product(values)
        if self.backend == "int8":
            y = y.float() / scale
        # AutoBitLinear rounds the dot product back to BF16 before multiplying by the scale.
        return y.to(dtype) * self.weight_scale


@cache
def rsr_dependencies():
    root = Path(__file__).resolve().parents[2] / "build" / "rsr-core"
    if not (root / "integrations/hf/model_infer.py").is_file():
        raise RuntimeError("Run bash llm/bitnet/setup_rsr.sh to prepare the optional RSR runtime")
    sys.path.insert(0, str(root))
    from integrations.hf.model_infer import RSRLinear
    from integrations.hf.model_prep import _load_best_k_map, preprocess_layer_cuda
    return RSRLinear, preprocess_layer_cuda, _load_best_k_map(None, "cuda")


def projection(layer, backend, runtime, name):
    if runtime != "rsr":
        return SPRBitLinear(layer, backend, runtime)
    if backend != "fp32":
        raise ValueError("upstream CUDA RSR-core requires --backend fp32")
    linear, preprocess, widths = rsr_dependencies()
    k = widths[f"{layer.out_features}x{layer.in_features}"]
    meta = dict(n_rows=layer.out_features, n_cols=layer.in_features, k=k,
                backend="cuda", weight_scale_mode="multiply")
    tensors = preprocess(layer.weight.detach().cpu(), k)
    return linear(name, meta, tensors, weight_scale=layer.weight_scale,
                  bias=layer.bias, rms_norm=layer.rms_norm)


def use_spr(model, backend, runtime="v9"):
    if backend not in BACKENDS:
        raise ValueError(f"unknown BitNet backend: {backend}")
    if backend == "hf":
        if runtime != "v9":
            raise ValueError("--backend hf runs the native model and cannot select an alternate runtime")
        return
    layers = [name for name, layer in model.named_modules() if isinstance(layer, AutoBitLinear)]
    if len(layers) != 210:
        raise ValueError(f"expected 210 BitLinear projections in BitNet 2B4T, found {len(layers)}")
    for name in layers:
        path, leaf = name.rsplit(".", 1)
        parent = model.get_submodule(path)
        layer = getattr(parent, leaf)
        setattr(parent, leaf, projection(layer, backend, runtime, name).train(layer.training))


def load_model(source=None, backend="fp32", runtime="v9"):
    source = source or os.getenv("BITNET_CHECKPOINT") or MODEL
    options = {"revision": REVISION} if source == MODEL else {}
    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa", trust_remote_code=False, **options,
    ).eval()
    use_spr(model, backend, runtime)
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **options)
    return model, tokenizer


def chat_inputs(tokenizer, prompt, device):
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt").to(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--backend", choices=BACKENDS, default="fp32")
    parser.add_argument("--runtime", choices=RUNTIMES, default="v9",
                        help="hybrid uses v11 for one token row; rsr uses upstream CUDA GEMV for each row")
    parser.add_argument("--checkpoint", help="local copy of the packed checkpoint")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    model, tokenizer = load_model(args.checkpoint, args.backend, args.runtime)
    inputs = chat_inputs(tokenizer, args.prompt, model.device)
    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                            temperature=1.0, top_p=1.0, pad_token_id=tokenizer.eos_token_id,
                            use_cache=True)
    print(tokenizer.decode(output[0, inputs.input_ids.size(1):], skip_special_tokens=True))


if __name__ == "__main__":
    main()
