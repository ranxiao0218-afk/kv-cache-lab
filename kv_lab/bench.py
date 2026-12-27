"""Time CPU decode on the same token stream, excluding prompt prefill."""

import argparse
import json
import platform
import statistics
from dataclasses import asdict
from time import perf_counter_ns

import torch

from .model import Config, Decoder, KVCache


@torch.inference_mode()
def compare(prompt: int, steps: int, repeats: int, kv_heads: int) -> dict:
    if min(prompt, steps, repeats) < 1:
        raise ValueError("prompt length, steps and repeats must be positive")
    cfg = Config(kv_heads=kv_heads)
    if prompt + steps > cfg.context:
        raise ValueError("prompt + steps exceeds the model context")
    torch.manual_seed(42)
    model = Decoder(cfg).eval()
    ids = torch.randint(cfg.vocab, (1, prompt + steps))
    cache = KVCache(model, 1, ids.shape[1])
    prefix, tail = ids[:, :prompt], ids[:, prompt:]
    chunks = tuple(tail.split(1, dim=1))
    prefixes = tuple(ids[:, : prompt + i] for i in range(1, steps + 1))

    def prefill():
        cache.reset()
        model(prefix, cache, last_only=True)

    # Correctness is a prerequisite for timing. Check each step, not only the last.
    prefill()
    reference = torch.cat([model(t, last_only=True) for t in prefixes], dim=1)
    actual = torch.cat([model(t, cache, last_only=True) for t in chunks], dim=1)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)

    def measure(cached):
        if cached:
            prefill()
        inputs = chunks if cached else prefixes
        state = cache if cached else None
        start = perf_counter_ns()
        for tokens in inputs:
            model(tokens, state, last_only=True)
        return (perf_counter_ns() - start) / 1e6 / steps

    # Warm both paths, then alternate order to reduce bias from CPU frequency changes.
    measure(False)
    measure(True)
    samples = {"full": [], "cached": []}
    for i in range(repeats):
        for cached in (False, True) if i % 2 == 0 else (True, False):
            samples["cached" if cached else "full"].append(measure(cached))
    median = {k: statistics.median(v) for k, v in samples.items()}
    return {
        "prompt": prompt,
        "steps": steps,
        "model": asdict(cfg),
        "max_abs_error": (reference - actual).abs().max().item(),
        "cache_bytes": cache.allocated_bytes,
        "median_ms_per_token": median,
        "speedup": median["full"] / median["cached"],
        "samples_ms_per_token": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", nargs="+", type=int, default=[16, 128, 512])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--kv-heads", type=int, choices=[1, 2, 4], default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        rows = [compare(n, args.steps, args.repeats, args.kv_heads) for n in args.prompts]
    except ValueError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "python": platform.python_version(),
                "system": platform.system(),
                "arch": platform.machine(),
                "device": "cpu",
                "threads": torch.get_num_threads(),
                "dtype": "float32",
                "seed": 42,
                "output_projection": "last position only for both paths",
                "measurements": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
