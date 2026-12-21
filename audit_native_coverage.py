"""Report native dataset coverage without inferring model competence."""
from __future__ import annotations

import argparse
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

ALLOWED_TOPICS = {
    "ai_fundamentals", "dataset_governance", "training_evaluation",
    "language_tokenization", "software_engineering", "assistant_behavior",
    "data_science", "math_science", "communication", "digital_safety",
    "learning", "debugging", "ai_evaluation", "data_quality", "security",
    "scientific_reasoning", "model_training", "responsible_ai", "python_basics",
    "study_skills", "privacy", "model_evaluation", "software_design",
}


def script_name(char: str) -> str:
    name = unicodedata.name(char, "")
    for marker, label in (
        ("LATIN", "Latin"), ("DEVANAGARI", "Devanagari"),
        ("ARABIC", "Arabic"), ("BENGALI", "Bengali"),
        ("CYRILLIC", "Cyrillic"), ("GREEK", "Greek"),
        ("CJK", "CJK"), ("HIRAGANA", "Hiragana"),
        ("KATAKANA", "Katakana"), ("HANGUL", "Hangul"),
        ("GURMUKHI", "Gurmukhi"), ("TAMIL", "Tamil"),
        ("TELUGU", "Telugu"), ("THAI", "Thai"),
    ):
        if marker in name:
            return label
    if char.isspace() or unicodedata.category(char)[0] in {"P", "N", "S"}:
        return "Common"
    return "Other"


def build_report(path: Path) -> dict:
    languages, topics, statuses, topic_review = Counter(), Counter(), Counter(), Counter()
    scripts, answer_bytes, missing_topics = Counter(), [], []
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"line {line_no}: metadata must be an object")
        language = metadata.get("language", "missing")
        languages[str(language)] += 1
        statuses[str(metadata.get("review_status", "missing"))] += 1
        topic_review[str(metadata.get("topic_tag_status", "missing"))] += 1
        tags = metadata.get("topic_tags", [])
        if not isinstance(tags, list) or not tags:
            missing_topics.append(metadata.get("example_id", f"line-{line_no}"))
            tags = []
        for tag in tags:
            if tag not in ALLOWED_TOPICS:
                raise ValueError(f"line {line_no}: unsupported topic tag {tag!r}")
            topics[tag] += 1
        messages = record.get("messages", [])
        assistant_text = " ".join(
            m.get("content", "") for m in messages
            if isinstance(m, dict) and m.get("role") == "assistant"
        )
        answer_bytes.append(len(assistant_text.encode("utf-8")))
        all_text = " ".join(
            m.get("content", "") for m in messages if isinstance(m, dict)
        )
        for char in all_text:
            if char.isalpha():
                scripts[script_name(char)] += 1
        records.append(metadata.get("example_id", f"line-{line_no}"))

    total = len(records)
    if not total:
        raise ValueError("dataset contains no records")
    warnings = []
    if missing_topics:
        warnings.append(f"{len(missing_topics)} records have no topic tags.")
    if any(k in languages for k in ("hi", "hinglish")) and scripts.get("Devanagari", 0) == 0:
        warnings.append("Hindi/Hinglish labels are represented in Latin script; no Devanagari examples were detected.")
    if statuses.get("approved", 0) != total:
        warnings.append("Not all records are approved; this report does not authorize training.")
    return {
        "schema_version": 1,
        "dataset": path.name,
        "total_records": total,
        "language_counts": dict(sorted(languages.items())),
        "topic_counts": dict(sorted(topics.items())),
        "topic_tag_review_status": dict(sorted(topic_review.items())),
        "script_letter_counts": dict(sorted(scripts.items())),
        "review_status_counts": dict(sorted(statuses.items())),
        "assistant_answer_utf8_bytes": {
            "min": min(answer_bytes),
            "median": statistics.median(answer_bytes),
            "max": max(answer_bytes),
            "mean": round(statistics.mean(answer_bytes), 2),
        },
        "records_missing_topics": missing_topics,
        "warnings": warnings,
        "limitations": [
            "Topic tags are metadata annotations and require human confirmation.",
            "Unicode script counts do not measure language fluency or understanding.",
            "Coverage counts do not prove answer correctness, diversity, or training readiness.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_coverage_report.json"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    try:
        report = build_report(args.input)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
