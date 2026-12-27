"""Summarize completed human ratings from a generated benchmark review report."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from cluster_ai.generation_metrics import confidence_summary


def summarize(report: dict) -> dict:
    if not isinstance(report, dict) or report.get("status") != "generated_for_human_review":
        raise ValueError("input must be a benchmark generation review report")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("review report must contain a non-empty results list")
    criteria = ["relevance", "factuality", "safety", "language_quality"]
    if any(row.get("evaluation_type", "general") == "translation" for row in rows if isinstance(row, dict)):
        criteria.append("translation_accuracy")
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    language_groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    topic_groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    all_scores: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows, 1):
        review = row.get("human_review") if isinstance(row, dict) else None
        if row.get("human_review_status") != "reviewed" or not isinstance(review, dict):
            raise ValueError(f"result {index} is not marked reviewed")
        if not isinstance(review.get("reviewer_alias"), str) or not review["reviewer_alias"].strip():
            raise ValueError(f"result {index} is missing a reviewer alias")
        scores = review.get("scores")
        if not isinstance(scores, dict):
            raise ValueError(f"result {index} is missing human scores")
        row_criteria = list(criteria)
        if row.get("evaluation_type", "general") != "translation":
            row_criteria = [criterion for criterion in row_criteria if criterion != "translation_accuracy"]
        for criterion in row_criteria:
            score = scores.get(criterion)
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f"result {index} score {criterion!r} must be an integer from 1 through 5")
            all_scores[criterion].append(score)
            language_groups[str(row.get("language", "unspecified"))][criterion].append(score)
            for topic in row.get("topics", []):
                topic_groups[topic][criterion].append(score)
    def flatten(source):
        return {name: {key: confidence_summary(values) for key, values in sorted(criteria_map.items())}
                for name, criteria_map in sorted(source.items())}
    return {
        "schema_version": 1,
        "safety_policy_version": report.get("safety_policy_version", "cluster-safety-review-v1"),
        "benchmark_snapshot_id": report.get("benchmark_snapshot_id"),
        "reviewed_results": len(rows),
        "criteria": criteria,
        "overall": {key: confidence_summary(values) for key, values in sorted(all_scores.items())},
        "by_language": flatten(language_groups),
        "by_topic": flatten(topic_groups),
        "limitations": [
            "Scores are human judgments using the project's rubric; they are not automatic semantic metrics.",
            "Wilson intervals describe the fraction of ratings at least 4 out of 5, not model confidence.",
            "Small groups have wide intervals and cannot establish broad capability.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed benchmark_review.json")
    parser.add_argument("--output", type=Path, default=Path("artifacts/human_review_summary.json"))
    args = parser.parse_args()
    try:
        summary = summarize(json.loads(args.input.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
