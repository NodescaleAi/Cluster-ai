"""Measure synthetic CPU inference throughput and first-token latency."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.resource_preflight import estimate_inference_memory_bytes


def benchmark(*, iterations: int = 5, prompt_tokens: int = 64,
              generated_tokens: int = 32, threads: int = 1) -> dict:
    for name, value in (("iterations", iterations), ("prompt_tokens", prompt_tokens),
                        ("generated_tokens", generated_tokens), ("threads", threads)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if prompt_tokens > 1024 or generated_tokens > 1024:
        raise ValueError("synthetic benchmark prompt and generation limits are capped at 1024 tokens")
    config = {"vocab_size": 256, "block_size": max(64, prompt_tokens),
              "n_embd": 32, "n_head": 4, "n_layer": 2, "dropout": 0.0}
    model = ClusterLanguageModel(**config).eval()
    torch.set_num_threads(threads)
    prompt = torch.randint(0, 256, (1, min(prompt_tokens, config["block_size"])), dtype=torch.long)
    first_samples = []
    total_samples = []
    with torch.inference_mode():
        for _ in range(iterations):
            started = time.perf_counter()
            model.generate(prompt, 1, top_k=1, do_sample=False)
            first_samples.append(time.perf_counter() - started)
            started = time.perf_counter()
            model.generate(prompt, generated_tokens, top_k=1, do_sample=False)
            total_samples.append(time.perf_counter() - started)
    total_seconds = sum(total_samples) / iterations
    try:
        import resource
        raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = int(raw_rss if platform.system() == "Darwin" else raw_rss * 1024)
    except (ImportError, AttributeError, OSError):
        peak_rss_bytes = None
    return {
        "schema_version": 1,
        "workload": "synthetic_random_byte_tokens",
        "device": "cpu",
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "threads": threads,
        "iterations": iterations,
        "prompt_tokens": int(prompt.size(1)),
        "generated_tokens": generated_tokens,
        "mean_first_token_latency_seconds": sum(first_samples) / iterations,
        "mean_full_generation_seconds": total_seconds,
        "generated_tokens_per_second": generated_tokens / total_seconds if total_seconds else 0.0,
        "estimated_peak_memory_bytes": estimate_inference_memory_bytes(config, 1),
        "process_peak_rss_bytes": peak_rss_bytes,
        "timings_are_environment_specific": True,
        "note": "Synthetic random-weight benchmark; not assistant-quality evidence. RSS is process-wide and platform-reported.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--generated-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = benchmark(iterations=args.iterations, prompt_tokens=args.prompt_tokens,
                           generated_tokens=args.generated_tokens, threads=args.threads)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
