import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import torch
from transformers import StaticCache, TextStreamer

from bitnet import chat_inputs, load_model

PROMPT = (
    "Count from one to two fifty writing the numbers in English letters. Start with one, two, three, four, five, ... and continue through to fifty. **DO NOT** output numbers (1, 2, 3), output them spelled out in letters"
    "Output only the comma-separated list."
)
MAX_NEW_TOKENS = 128


def generate(model, tokenizer, inputs, max_new_tokens, streamer=None):
    return model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        temperature=1.0,
        top_p=1.0,
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )


class GraphDecoder:
    """Greedy decoding: eager prefill, then one CUDA graph replay per token."""

    def __init__(self, model, inputs, max_new_tokens):
        self.model = model
        self.prompt = inputs.input_ids
        self.max_new_tokens = max_new_tokens
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        length = self.prompt.size(1) + max_new_tokens
        device = model.device
        self.cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=length,
                                 device=device, dtype=model.dtype)
        self.slots = torch.arange(length, device=device)
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.prefill()
        for _ in range(3):
            self.step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()

    def prefill(self):
        length = self.prompt.size(1)
        out = self.model(input_ids=self.prompt, cache_position=self.slots[:length],
                         past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.ids.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
        self.pos.fill_(length)

    def step(self):
        mask = (self.slots <= self.pos).view(1, 1, 1, -1)
        out = self.model(input_ids=self.ids, position_ids=self.pos.view(1, 1),
                         cache_position=self.pos, attention_mask=mask,
                         past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.ids.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
        self.pos.add_(1)

    def run(self, streamer=None):
        self.prefill()
        if streamer is not None:
            streamer.put(self.prompt)
        tokens = []
        while True:
            tokens.append(self.ids.item())
            if streamer is not None:
                streamer.put(torch.tensor([tokens[-1]]))
            if tokens[-1] in self.eos or len(tokens) == self.max_new_tokens:
                if streamer is not None:
                    streamer.end()
                return tokens
            self.graph.replay()


class LiveText(TextStreamer):
    """Collects streamed text so two generations can be drawn side by side."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.text = ""
        self.tokens = 0
        self.finished = None

    def put(self, value):
        if not self.next_tokens_are_prompt:
            self.tokens += 1
        super().put(value)

    def on_finalized_text(self, text, stream_end=False):
        self.text += text
        if stream_end:
            self.finished = time.perf_counter()


@torch.inference_mode()
def prepare(checkpoint, backend, runtime, gpu):
    with torch.cuda.device(gpu):
        model, tokenizer = load_model(checkpoint, backend, runtime)
        inputs = chat_inputs(tokenizer, PROMPT, model.device)
        stream = torch.cuda.Stream(device=model.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            generate(model, tokenizer, inputs, max_new_tokens=8)
            decoder = GraphDecoder(model, inputs, MAX_NEW_TOKENS)
        stream.synchronize()
    return tokenizer, decoder, stream


@torch.inference_mode()
def measure(tokenizer, decoder, stream, start):
    if start is not None:
        start.wait()
    with torch.cuda.stream(stream):
        begin = time.perf_counter()
        tokens = decoder.run()
        stream.synchronize()
        elapsed = time.perf_counter() - begin

    answer = tokenizer.decode(tokens, skip_special_tokens=True)
    return len(tokens), elapsed, answer


@torch.inference_mode()
def solo(case, name):
    tokenizer, decoder, stream = case
    print(f"\n=== START {name} ===", flush=True)
    with torch.cuda.stream(stream):
        begin = time.perf_counter()
        tokens = decoder.run(TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True))
        stream.synchronize()
        elapsed = time.perf_counter() - begin
    print(f"=== END {name}  {len(tokens)} tokens  {elapsed:.3f} s  "
          f"{len(tokens) / elapsed:.2f} tokens/s ===")


def race(cases, names):
    streamers = [LiveText(tokenizer) for tokenizer, _, _ in cases]
    start = Barrier(len(cases))

    def run(case, streamer):
        _, decoder, stream = case
        start.wait()
        with torch.inference_mode(), torch.cuda.stream(stream):
            decoder.run(streamer)
            stream.synchronize()

    width = shutil.get_terminal_size().columns
    print("\nLive race (untimed):" + "\n" * (len(cases) + 1), end="")
    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        jobs = [pool.submit(run, *pair) for pair in zip(cases, streamers)]
        while True:
            done = all(job.done() for job in jobs)
            print(f"\033[{len(cases)}F", end="")
            for name, s in zip(names, streamers):
                status = f" done {s.finished - begin:.2f} s" if s.finished else ""
                head = f"{name:<4} {s.tokens:3d} tok{status} | "
                tail = s.text.replace("\n", " ")[-max(width - len(head) - 1, 0):]
                print(f"\033[2K{head}{tail}", flush=True)
            if done:
                break
            time.sleep(0.05)
        for job in jobs:
            job.result()


def main():
    parser = argparse.ArgumentParser(description="Compare native and SPR BitNet generation.")
    parser.add_argument("--checkpoint")
    parser.add_argument("--gpus", type=int, nargs=2, default=(0, 0), metavar=("NATIVE", "SPR"))
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--only", choices=("hf", "spr"),
                        help="load one model and stream its full response live")
    args = parser.parse_args()

    if args.only == "hf":
        solo(prepare(args.checkpoint, "hf", "v9", args.gpus[0]), "Native PyTorch")
        return
    if args.only == "spr":
        solo(prepare(args.checkpoint, "fp32", "hybrid", args.gpus[1]), "SPR hybrid")
        return

    native = prepare(args.checkpoint, "hf", "v9", args.gpus[0])
    spr = prepare(args.checkpoint, "fp32", "hybrid", args.gpus[1])

    if args.serial:
        results = [measure(*case, None) for case in (native, spr)]
    else:
        start = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(measure, *case, start) for case in (native, spr)]
            results = [job.result() for job in jobs]
    race((native, spr), ("HF", "SPR"))

    rates = []
    for name, gpu, (count, elapsed, answer) in zip(
        ("Native PyTorch", "SPR hybrid"), args.gpus, results, strict=True
    ):
        rate = count / elapsed
        rates.append(rate)
        print(f"\n{name} (GPU {gpu})  {count} tokens  {elapsed:.3f} s  {rate:.2f} tokens/s")
        print(answer)
    print(f"\nSPR / native throughput = {rates[1] / rates[0]:.2f}x")


if __name__ == "__main__":
    main()

