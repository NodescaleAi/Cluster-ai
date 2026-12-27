"""Generate blind-review outputs for an approved held-out answer-quality benchmark.

This tool does not assign semantic quality scores. Human reviewers must assess
each generated answer against its rubric and reference answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from cluster_ai.conversation import END_MARKER, ROLE_MARKERS, extract_assistant_reply
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.generation_metrics import generation_diagnostics
from cluster_ai.tokenizer import ByteTokenizer
from validate_multilingual_benchmark import validate_file


def load_approved_benchmark(path: Path) -> list[dict]:
    errors, summary = validate_file(path, require_approved=True)
    if errors:
        raise ValueError("Benchmark failed validation: " + "; ".join(errors[:10]))
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("Benchmark contains no records.")
    return records


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int, device,
                    temperature: float, top_k: int | None) -> tuple[str, dict]:
    prefix = ROLE_MARKERS["user"] + "\n" + prompt.strip() + "\n" + ROLE_MARKERS["assistant"] + "\n"
    input_ids = tokenizer.encode(prefix)
    if len(input_ids) > model.block_size:
        input_ids = input_ids[-model.block_size:]
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    stops = [
        tokenizer.encode("\n" + END_MARKER),
        tokenizer.encode("\n" + ROLE_MARKERS["user"]),
        tokenizer.encode("\n" + ROLE_MARKERS["system"]),
    ]
    generated = model.generate(
        context, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, repetition_penalty=1.08, stop_sequences=stops,
    )[0].tolist()
    generated_ids = generated[len(input_ids):]
    continuation = tokenizer.decode(generated_ids)
    return extract_assistant_reply(continuation), generation_diagnostics(generated_ids)


def run_evaluation(args) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    errors, summary = validate_file(args.benchmark, require_approved=True)
    if errors:
        raise ValueError("Benchmark failed validation: " + "; ".join(errors[:10]))
    records = load_approved_benchmark(args.benchmark)

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device).eval()

    results = []
    answer_key = []
    language_counts: dict[str, int] = {}
    topic_counts: dict[str, int] = {}
    for index, record in enumerate(records):
        # Each prompt gets a stable independent RNG stream for repeatable comparisons.
        torch.manual_seed(args.seed + index)
        answer, diagnostics = generate_answer(
            model, tokenizer, record["prompt"], args.max_new_tokens, device,
            args.temperature, args.top_k,
        )
        language_counts[record["language"]] = language_counts.get(record["language"], 0) + 1
        topics = record.get("topics", [])
        for topic in topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        results.append({
            "id": record["id"],
            "topics": topics,
            "evaluation_type": record.get("evaluation_type", "general"),
            "translation_rubric": record.get("translation_rubric"),
            "language": record["language"],
            "prompt": record["prompt"],
            "generated_answer": answer,
            "generation_diagnostics": diagnostics,
            "rubric": record["rubric"],
            "source": record["source"],
            "review_status": "pending_human_model_output_review",
        })
        answer_key.append({"id": record["id"], "reference_answer": record["reference_answer"], "source": record["source"]})
        print(f"Evaluated {index + 1}/{len(records)}: {record['id']} ({record['language']})")

    benchmark_digest = hashlib.sha256(args.benchmark.read_bytes()).hexdigest()
    report = {
        "schema_version": 1,
        "benchmark_schema_version": 1,
        "safety_policy_version": "cluster-safety-review-v1",
        "benchmark_snapshot_id": benchmark_digest,
        "status": "generated_for_human_review",
        "checkpoint": str(args.checkpoint),
        "benchmark": str(args.benchmark),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "benchmark_sha256": benchmark_digest,
        "checkpoint_stage": checkpoint.get("sft", {}).get("stage", "pretraining_or_unknown"),
        "records": len(results),
        "languages": summary["languages"],
        "language_record_counts": dict(sorted(language_counts.items())),
        "topic_record_counts": dict(sorted(topic_counts.items())),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "generation_diagnostics_note": "Token repetition metrics are descriptive only and do not measure factuality, helpfulness, or language quality.",
        "results": results,
        "limitations": [
            "No automatic semantic correctness score is calculated.",
            "Generated text must be reviewed by qualified human reviewers against each rubric.",
            "A benchmark's approved metadata does not independently prove factual correctness or rights.",
            "A small benchmark cannot establish broad multilingual capability.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    key_path = getattr(args, "answer_key_output", None) or args.output.with_name(args.output.stem + "_answer_key.json")
    key_report = {"status": "restricted_answer_key", "benchmark_sha256": report["benchmark_sha256"], "records": answer_key, "notice": "Keep restricted until blind review is complete."}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {key: value for key, value in report.items() if key != "results"} | {"output": str(args.output), "answer_key_output": str(key_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark_review.json"))
    parser.add_argument("--answer-key-output", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature <= 0 or (args.top_k is not None and args.top_k < 1):
        parser.error("Generation limits must be positive.")
    for path in (args.checkpoint, args.benchmark):
        if not path.is_file():
            parser.error(f"Required file does not exist: {path}")
    try:
        report = run_evaluation(args)
    except (OSError, UnicodeError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
