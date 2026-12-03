import os
from functools import cache
from pathlib import Path

import torch
from torch import nn
from torch.utils.cpp_extension import load
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "SpectraSuite/TriLM_390M_Unpacked"
REVISION = "79cd1fe5a9650ea5342baa2034ecb1b2aaf792e9"
PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


@cache
def extension():
    width = int(os.getenv("TRILM_WIDTH", "4"))
    flipped = int(os.getenv("TRILM_FLIPPED", "0"))
    if width not in (2, 4, 8) or flipped not in (0, 1):
        raise ValueError("Unsupported SPR build configuration")

    return load(
        f"trilm_spr_v8_kw{width}_f{flipped}",
        [str(Path(__file__).with_name("spr_linear.cu"))],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", f"-DSPR_WIDTH={width}", f"-DSPR_FLIPPED={flipped}"],
    )


class SPRLinear(nn.Module):
    def __init__(self, dense):
        super().__init__()

        weight = dense.weight.detach().cpu()
        self.out_features, self.in_features = weight.shape
        assert dense.bias is None and weight.dtype == torch.float16

        self.gamma = float(weight.abs().max())
        ternary = weight.sign().to(torch.int8)
        if not torch.equal(ternary.to(weight.dtype) * self.gamma, weight):
            raise ValueError("Weights do not share one exact ternary scale")

        self.op = extension().linear
        for name, buffer in zip(
            ("blocks", "slots", "rows"),
            extension().pack(ternary.t().contiguous()),
            strict=True,
        ):
            self.register_buffer(name, buffer)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width differs from packed K")

        y = self.op(
            x.reshape(-1, self.in_features),
            self.blocks, self.slots, self.rows,
            self.out_features, self.gamma,
        )
        return y.reshape(*x.shape[:-1], self.out_features)


def projections(model):
    for i, layer in enumerate(model.model.layers):
        for group, names in PROJECTIONS.items():
            parent = getattr(layer, group)
            for name in names:
                yield f"{i}.{group}.{name}", parent, name


def load_models():
    source = os.getenv("TRILM_CHECKPOINT", MODEL)
    options = {"revision": REVISION} if source == MODEL else {}

    def load_dense():
        return AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            **options,
        ).eval()

    baseline = load_dense().cuda()
    candidate = load_dense()

    layers = list(projections(candidate))
    if len(layers) != 168:
        raise ValueError(f"Expected 168 projections, got {len(layers)}")
    for _, parent, name in layers:
        setattr(parent, name, SPRLinear(getattr(parent, name)))

    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    return baseline, candidate.cuda().eval(), tokenizer
