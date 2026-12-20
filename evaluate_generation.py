"""Run checkpoint-backed responses against an approved human-reviewed prompt benchmark.

This records model outputs for human review. It does not assign semantic quality,
factuality, safety, or language-fluency scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from chat import generate_reply
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.evaluation import sha256_file
from cluster_ai.generation_metrics import generation_diagnostics
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from validate_multilingual_benchmark import validate_file


def load_approved_records(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors, summary = validate_file(path, require_approved=True)
    if errors:
        raise ValueError("Benchmark validation failed: " + "; ".join(errors))
    with path.open("r", encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    return records, summary


def evaluate_records(
    model,
    tokenizer: ByteTokenizer,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate one response per approved benchmark prompt; leave scoring to reviewers."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if temperature <= 0 or not torch.isfinite(torch.tensor(temperature)):
        raise ValueError("temperature must be finite and greater than zero")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    results = []
    for index, record in enumerate(records):
        torch.manual_seed(seed + index)
        response = generate_reply(
            model,
            tokenizer,
            [{"role": "user", "content": record["prompt"]}],
            device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        response_ids = tokenizer.encode(response)
        results.append({
            "id": record["id"],
            "language": record["language"],
            "prompt": record["prompt"],
            "reference_answer": record["reference_answer"],
            "rubric": record["rubric"],
            "generated_response": response,
            "generation_diagnostics": generation_diagnostics(response_ids),
            "human_review_status": "pending",
        })
    return results


def run_evaluation(
    checkpoint_path: Path,
    benchmark_path: Path,
    *,
    force_cpu: bool = False,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Benchmark not found: {benchmark_path}")

    records, benchmark_summary = load_approved_records(benchmark_path)
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    outputs = evaluate_records(
        model, tokenizer, records, device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    )
    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_step": checkpoint.get("step"),
        "device": str(device),
        "benchmark": str(benchmark_path),
        "benchmark_sha256": sha256_file(benchmark_path),
        "benchmark_summary": benchmark_summary,
        "generation_settings": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
        },
        "outputs": outputs,
        "limitations": [
            "Generated text is not automatically scored for correctness, helpfulness, safety, or fluency.",
            "Human reviewers must assess each response using the benchmark rubric.",
            "A successful run proves checkpoint inference only, not that the model is useful or well-trained.",
            "Only approved benchmark records are accepted; pending records are rejected.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True, help="Approved benchmark JSONL")
    parser.add_argument("--output", type=Path, default=Path("artifacts/generation_evaluation.json"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    try:
        report = run_evaluation(
            args.checkpoint,
            args.benchmark,
            force_cpu=args.cpu,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
