"""Validate the held-out Cluster Flash capability evaluation candidate set.

This file is evaluation-only. Pending human review is intentional; it is not
training data and cannot be used by the approved generation evaluator.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

LANGUAGES = {"en", "hi", "hinglish"}
CATEGORIES = {"conversation", "coding", "mathematics", "reasoning"}
FIELDS = {"id", "language", "category", "prompt", "review_criteria", "review_status"}


def validate(path: Path) -> dict:
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    languages: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    total = 0

    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict) or set(record) != FIELDS:
            raise ValueError(f"line {line_number}: expected exactly {sorted(FIELDS)}")
        item_id = record["id"]
        language = record["language"]
        category = record["category"]
        prompt = record["prompt"]
        criteria = record["review_criteria"]
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen_ids:
            raise ValueError(f"line {line_number}: invalid or duplicate id")
        if language not in LANGUAGES:
            raise ValueError(f"line {line_number}: unsupported language")
        if category not in CATEGORIES:
            raise ValueError(f"line {line_number}: unsupported category")
        if not isinstance(prompt, str) or not prompt.strip() or prompt.strip() in seen_prompts:
            raise ValueError(f"line {line_number}: empty or duplicate prompt")
        if not isinstance(criteria, str) or not criteria.strip():
            raise ValueError(f"line {line_number}: review criteria must be non-empty")
        if record["review_status"] != "pending_human_review":
            raise ValueError(f"line {line_number}: candidate must remain pending human review")
        seen_ids.add(item_id)
        seen_prompts.add(prompt.strip())
        languages[language] += 1
        categories[category] += 1
        total += 1

    if total == 0:
        raise ValueError("evaluation candidate set is empty")
    missing_languages = LANGUAGES - languages.keys()
    missing_categories = CATEGORIES - categories.keys()
    if missing_languages or missing_categories:
        raise ValueError(
            f"coverage missing languages={sorted(missing_languages)} "
            f"categories={sorted(missing_categories)}"
        )
    return {
        "records": total,
        "languages": dict(sorted(languages.items())),
        "categories": dict(sorted(categories.items())),
        "training_eligible": False,
        "review_status": "pending_human_review",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/evaluation/cluster_flash_capabilities_v1.jsonl"),
    )
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.input), ensure_ascii=False, sort_keys=True))
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"Invalid Cluster Flash evaluation candidates: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
