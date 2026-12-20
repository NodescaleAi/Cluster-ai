"""Check exact-text contamination between approved SFT training data and held-out benchmark."""
from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from validate_conversation_dataset import validate_record
from validate_multilingual_benchmark import validate_file as validate_benchmark


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def collect_training_text(path: Path) -> set[str]:
    found = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"training line {line_no}: invalid JSON: {exc.msg}") from exc
        metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
        if metadata.get("evaluation_only") is True or metadata.get("split") in {"evaluation", "heldout", "test"}:
            raise ValueError(f"training line {line_no}: evaluation-only record found in training input")
        errors, _ = validate_record(record, require_approved=True)
        if errors:
            raise ValueError(f"training line {line_no}: " + "; ".join(errors))
        for message in record["messages"]:
            content = normalize(message["content"])
            if content:
                found.add(content)
    if not found:
        raise ValueError("training dataset contains no usable message text")
    return found


def audit_leakage(training_path: Path, benchmark_path: Path) -> dict:
    training_text = collect_training_text(training_path)
    errors, summary = validate_benchmark(benchmark_path, require_approved=True)
    if errors:
        raise ValueError("held-out benchmark is not approved/valid: " + "; ".join(errors[:10]))

    overlaps = []
    near_duplicates = []
    seen_ids = set()
    for line_no, raw in enumerate(benchmark_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        if record["id"] in seen_ids:
            raise ValueError(f"benchmark line {line_no}: duplicate id {record['id']!r}")
        seen_ids.add(record["id"])
        for field in ("prompt", "reference_answer"):
            value = normalize(record[field])
            if value and value in training_text:
                overlaps.append({"id": record["id"], "field": field})
                continue
            if len(value) >= 40:
                best = max(
                    (SequenceMatcher(None, value, candidate).ratio()
                     for candidate in training_text if len(candidate) >= 40),
                    default=0.0,
                )
                if best >= 0.92:
                    near_duplicates.append({"id": record["id"], "field": field,
                                            "similarity": round(best, 4),
                                            "review_required": True})

    return {
        "status": "passed" if not overlaps and not near_duplicates else "failed",
        "training_unique_message_texts": len(training_text),
        "benchmark_records": summary["records"],
        "benchmark_languages": summary["languages"],
        "exact_text_overlaps": overlaps,
        "near_duplicate_candidates": near_duplicates,
        "near_duplicate_threshold": 0.92,
        "limitations": [
            "Near-duplicate matching is a lexical heuristic and requires human inspection.",
            "It does not detect semantic leakage, shared facts, or contamination in model pretraining.",
            "A human must keep evaluation material private from training authors and inspect split provenance.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="Approved SFT training JSONL only")
    parser.add_argument("--benchmark", type=Path, required=True, help="Separate approved held-out benchmark JSONL")
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation_leakage_audit.json"))
    args = parser.parse_args()
    for path in (args.training, args.benchmark):
        if not path.is_file():
            parser.error(f"Required file does not exist: {path}")
    try:
        report = audit_leakage(args.training, args.benchmark)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
