"""Measure UTF-8 byte tokenizer throughput on a fixed multilingual workload."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from cluster_ai.tokenizer import ByteTokenizer


DEFAULT_SAMPLES = [
    "Cluster AI builds language models from reviewed native data.",
    "नमस्ते! आज हम हिंदी में बात करेंगे।",
    "Namaste! Aaj hum Hinglish mein baat karenge.",
    "العربية والإنجليزية معاً",
]


def benchmark(samples: list[str], iterations: int = 100) -> dict:
    if not isinstance(samples, list) or not samples or any(not isinstance(s, str) for s in samples):
        raise ValueError("samples must be a non-empty list of strings.")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer.")

    tokenizer = ByteTokenizer()
    encoded_bytes = sum(len(tokenizer.encode(sample)) for sample in samples)
    characters = sum(len(sample) for sample in samples)
    if encoded_bytes == 0:
        raise ValueError("benchmark samples must contain at least one UTF-8 byte.")

    encode_start = time.perf_counter()
    encoded = None
    for _ in range(iterations):
        encoded = [tokenizer.encode(sample) for sample in samples]
    encode_seconds = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    decoded = None
    for _ in range(iterations):
        decoded = [tokenizer.decode(tokens) for tokens in encoded]
    decode_seconds = time.perf_counter() - decode_start

    if decoded != samples:
        raise RuntimeError("Tokenizer benchmark detected a failed round trip.")

    total_bytes = encoded_bytes * iterations
    return {
        "benchmark": "utf8-byte-tokenizer-v1",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "sample_count": len(samples),
        "iterations": iterations,
        "characters_per_iteration": characters,
        "utf8_bytes_per_iteration": encoded_bytes,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "encode_bytes_per_second": total_bytes / encode_seconds if encode_seconds > 0 else None,
        "decode_bytes_per_second": total_bytes / decode_seconds if decode_seconds > 0 else None,
        "round_trip_passed": True,
        "timings_are_environment_specific": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = benchmark(DEFAULT_SAMPLES, args.iterations)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
