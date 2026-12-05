# Running TriLM and BitNet with SPR

Both integrations run pretrained ternary language models on one NVIDIA GPU. Hugging Face Transformers loads the checkpoint, tokenizes the prompt, runs attention and manages the key/value (KV) cache during generation. SPR replaces the attention and feed-forward **weight projections** inside each transformer block. The embedding and final vocabulary projection use the original model implementation.

| Model | Input to the model | Ternary projections | SPR kernel |
|---|---|---:|---|
| [TriLM 390M](#trilm-390m) | Text to continue | 168 | v8 for prompt processing and token generation |
| [BitNet b1.58 2B4T](#bitnet-b158-2b4t) | A user message formatted with the checkpoint's chat template | 210 | v9 throughout, or v9 with v11 for one token row |

## Setup

Run the commands below from the **repository root** on a GPU node. On the D-INFK cluster, request an interactive GPU from the login node if you need one.

```bash
srun --pty -A dphpc --gpus=5060ti:1 --cpus-per-task=3 --mem=16G -t 01:00:00 bash --login
```

If you already have the project's cluster environment in your scratch directory, activate it on the GPU node. This helper also selects the local TriLM checkpoint and the flipped v8 grid.

```bash
source "/scratch/users/$USER/trilm-v8/activate-trilm.sh"
```

For a fresh environment, the tested setup uses Python 3.12, CUDA toolkit 12.9 (including `nvcc`), and the following packages. PyTorch builds and caches the CUDA extension on first use.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install transformers==4.55.4 accelerate==1.16.0 ninja
```

By default the loaders fetch the pinned checkpoints listed below from Hugging Face. For offline runs, point `TRILM_CHECKPOINT` or `BITNET_CHECKPOINT` at a local snapshot containing both the model and tokenizer. BitNet also accepts `--checkpoint PATH`.

## TriLM 390M

The [TriLM adapter](trilm/model.py) loads `SpectraSuite/TriLM_390M_Unpacked` at revision `79cd1fe5a9650ea5342baa2034ecb1b2aaf792e9`. It verifies that every weight in each converted projection is exactly a ternary sign times a single scale for that projection. It packs the signs once at model load. At inference, v8 reads FP16 activations, accumulates the signed sums in FP32, applies the projection scale, and writes FP16 outputs. This applies to the four attention projections (query, key, value, output) and the three feed-forward projections (gate, up, down) in each of 24 blocks.

Generate a continuation, verify it against the dense FP16 model, or run the benchmark with these commands.

```bash
python llm/trilm/model.py "Once upon a time, in a small village" --max-new-tokens 32
python llm/trilm/verify.py
python llm/trilm/benchmark.py
```

The verifier compares all 168 projections, checks CUDA graph replay, and prints the generated continuations for three fixed prompts. The benchmark compares dense and SPR projection latency with warm and evicted caches, then measures full-model prompt processing (**prefill**) and cached token generation (**decode**) in tokens/s.

`TRILM_WIDTH` sets the number of output columns per weight block (2, 4 or 8, default 4). `TRILM_FLIPPED=1` places weight blocks on the CUDA grid's x-axis. The code default is 0. To select a configuration explicitly, for example:

```bash
TRILM_WIDTH=4 TRILM_FLIPPED=1 python llm/trilm/benchmark.py
```

## BitNet b1.58 2B4T

The [BitNet adapter](bitnet/bitnet.py) loads Microsoft's packed `microsoft/bitnet-b1.58-2B-4T` checkpoint at revision `04c3b9ad9361b824064a1f25ea60a8be9599b127`. It converts all 210 BitLinear projections to width-4 SPR. Choose the kernel independently of the activation arithmetic.

| Option | What it selects |
|---|---|
| `--runtime v9` (default) | v9 groups opposite ternary weight patterns and handles every projection shape. |
| `--runtime hybrid` | v11 assigns a warp to each weight block when the input has exactly one token row, as in batch-1 cached decode. Multi-token prompts and multirow batches use v9. The kernels share packed row indices. |
| `--backend fp32` (default) | The checkpoint quantizer dequantizes each activation code and rounds it to BF16. SPR widens those values to FP32 to perform the sums. |
| `--backend int8` | SPR reads raw INT8 activation codes, accumulates in INT32, and dequantizes the result using the token's scale. Moving the rounding step can change logits and generated tokens. |
| `--backend hf` | Runs the native Hugging Face reference. Use this option alone. |

Both SPR arithmetic paths return the projection to BF16 before applying the checkpoint's weight scale. To try the same prompt three ways:

```bash
python llm/bitnet/bitnet.py --runtime v9 "What is the capital of Switzerland?"
python llm/bitnet/bitnet.py --runtime hybrid "What is the capital of Switzerland?"
python llm/bitnet/bitnet.py --runtime hybrid --backend int8 "What is the capital of Switzerland?"
```

The verifier checks projection arithmetic, prompt logits, and 12 greedy decode steps against the native Hugging Face model on two prompts. Choose the runtime and backend you want to check. The benchmark compares **v9 versus hybrid** for the chosen backend on one resident model. It reports prefill in ms and batch-1 decode in ms/token.

```bash
python llm/bitnet/verify.py --runtime hybrid --backend fp32
python llm/bitnet/verify.py --runtime hybrid --backend int8
python llm/bitnet/benchmark.py --backend fp32
python llm/bitnet/benchmark.py --backend int8
```
