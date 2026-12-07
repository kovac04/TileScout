"""Compare cached greedy decode on TinyLlama shapes, or a local checkpoint."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import StaticCache

from tilescout.bench.environment import environment
from tilescout.bench.problems import make_inputs
from tilescout.costmodel.model import Roofline
from tilescout.integrations.tinyllama import load_model, register_decode
from tilescout.tuner import Tuner


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local model directory (optional)")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.json"), help="calibration JSON")
    parser.add_argument("--output", type=Path, default=Path("artifacts/tinyllama.json"))
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.prompt_tokens, args.decode_steps, args.repeats) < 1:
        parser.error("prompt length, decode steps and repeats must be positive")

    env = environment()
    calibrated = json.loads(args.model.read_text())
    if env != calibrated["environment"]:
        parser.error("model was calibrated on a different GPU/software stack")
    torch.manual_seed(args.seed)
    model = load_model(args.checkpoint)
    cfg = model.config
    capacity = args.prompt_tokens + args.decode_steps
    if capacity > cfg.max_position_embeddings:
        parser.error("prompt plus decode exceeds the model context length")
    prompt = torch.randint(cfg.vocab_size, (1, args.prompt_tokens), device="cuda")
    positions = torch.arange(capacity, device="cuda")
    decode_positions = positions[args.prompt_tokens:].split(1)
    width = cfg.head_dim or cfg.hidden_size // cfg.num_attention_heads
    synthetic = make_inputs("attention", dict(m=1, n=capacity, k=width, heads=cfg.num_attention_heads,
                                              kv_heads=cfg.num_key_value_heads), args.seed)
    roofline = Roofline(env["sms"], tuple(calibrated["coefficients"]["attention"]))
    chosen = Tuner(roofline, calibrated["budget"], top_k=8).tune("attention", *synthetic, causal=True)
    register_decode(chosen.config)
    mode = "max-autotune-no-cudagraphs"

    def prefill():
        cfg._attn_implementation = "sdpa"
        cache = StaticCache(config=cfg, max_cache_len=capacity)
        torch.cuda.synchronize()
        start = perf_counter()
        first = model(input_ids=prompt, past_key_values=cache, cache_position=positions[:args.prompt_tokens],
                      use_cache=True, logits_to_keep=1).logits.argmax(-1)
        torch.cuda.synchronize()
        return cache, first, perf_counter() - start

    def decode(token, cache, position):
        return model(input_ids=token, past_key_values=cache, cache_position=position,
                     use_cache=True, logits_to_keep=1).logits

    variants = {"eager": ("sdpa", decode),
                "inductor": ("sdpa", torch.compile(decode, fullgraph=True, mode=mode)),
                "tilescout": ("tilescout_decode", torch.compile(decode, fullgraph=True, mode=mode))}

    def first_step(name):
        cache, token, _ = prefill()
        cfg._attn_implementation, forward = variants[name]
        torch.cuda.synchronize()
        start = perf_counter()
        logits = forward(token, cache, decode_positions[0])
        torch.cuda.synchronize()
        return logits, perf_counter() - start

    reference, startup = first_step("eager")
    first_call = {"eager": startup}
    for name in ("inductor", "tilescout"):
        print(f"compiling {name} decode", flush=True)
        logits, first_call[name] = first_step(name)
        torch.testing.assert_close(logits, reference, rtol=2e-2, atol=2e-2)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        first_step("tilescout")
    kernel_calls = sum(e.device_type == torch.autograd.DeviceType.CUDA and "attention_kernel" in e.name
                       for e in profiler.events())
    if kernel_calls != cfg.num_hidden_layers:
        raise RuntimeError(f"expected {cfg.num_hidden_layers} TileScout launches, saw {kernel_calls}")

    def run(name):
        cache, token, ttft = prefill()
        cfg._attn_implementation, forward = variants[name]
        start = perf_counter()
        for position in decode_positions:
            token = forward(token, cache, position).argmax(-1)
        torch.cuda.synchronize()
        return perf_counter() - start, ttft

    def verify_decode(name):
        cache, token, _ = prefill()
        cfg._attn_implementation, forward = variants[name]
        logits = []
        for position in decode_positions:
            current = forward(token, cache, position)
            logits.append(current)
            token = current.argmax(-1)
        return torch.cat(logits, dim=1)

    names = list(variants)
    timings = {name: [] for name in names}
    expected = verify_decode("eager")
    for name in names[1:]:
        actual = verify_decode(name)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual.argmax(-1), expected.argmax(-1))
    for repeat in range(args.repeats):
        for name in (names if repeat % 2 == 0 else names[::-1]):
            timings[name].append(run(name))
    results = {}
    for name, samples in timings.items():
        decode_seconds, prefill_seconds = zip(*samples)
        results[name] = dict(tokens_per_second=args.decode_steps / median(decode_seconds),
                             ttft_ms=1000 * median(prefill_seconds), prefill_seconds=prefill_seconds,
                             decode_seconds=decode_seconds, first_decode_call_seconds=first_call[name])
        print(f"{name}: {results[name]['tokens_per_second']:.2f} tok/s, "
              f"{results[name]['ttft_ms']:.2f} ms to first token", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        environment=env, weights="local_checkpoint" if args.checkpoint else "random_initialization",
        parameter_count=sum(p.numel() for p in model.parameters()), compile_mode=mode,
        batch=1, seed=args.seed, prompt_tokens=args.prompt_tokens, decode_steps=args.decode_steps,
        prefill_policy="eager SDPA for all variants", dtype="float16", attention_config=asdict(chosen.config),
        attention_tuning_seconds=chosen.wall_seconds, observed_custom_kernel_calls=kernel_calls,
        decode_validation="greedy tokens and logits compared to eager at every step",
        results=results,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
