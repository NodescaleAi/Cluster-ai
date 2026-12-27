#!/usr/bin/env python3
"""Validate a human-reviewed multilingual answer-quality benchmark JSONL file."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from collections import Counter
from pathlib import Path
from typing import Any

LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]+)*$")
REQUIRED = ("id", "language", "prompt", "reference_answer", "rubric", "source", "review_status")
SOURCE_REQUIRED = ("id", "license", "attribution")
ALLOWED_REVIEW_STATES = {"pending", "approved", "rejected"}


def validate_record(record: Any, line_number: int) -> list[str]:
    errors: list[str] = []
    prefix = f"line {line_number}"
    if not isinstance(record, dict):
        return [f"{prefix}: record must be a JSON object"]

    for key in REQUIRED:
        if key not in record:
            errors.append(f"{prefix}: missing required field '{key}'")

    if "id" in record and (not isinstance(record["id"], str) or not record["id"].strip()):
        errors.append(f"{prefix}: 'id' must be a non-empty string")
    if "language" in record and (
        not isinstance(record["language"], str) or not LANGUAGE_CODE.fullmatch(record["language"])
    ):
        errors.append(f"{prefix}: 'language' must be a language tag such as 'hi' or 'ur'")
    for key in ("prompt", "reference_answer"):
        if key in record and (not isinstance(record[key], str) or not record[key].strip()):
            errors.append(f"{prefix}: '{key}' must be a non-empty string")
    if "rubric" in record:
        rubric = record["rubric"]
        if not isinstance(rubric, list) or not rubric or any(not isinstance(item, str) or not item.strip() for item in rubric):
            errors.append(f"{prefix}: 'rubric' must be a non-empty list of non-empty strings")
    if "topics" in record:
        topics = record["topics"]
        if (not isinstance(topics, list) or
                any(not isinstance(topic, str) or not topic.strip() for topic in topics) or
                len(topics) != len(set(topics))):
            errors.append(f"{prefix}: 'topics' must be a list of unique non-empty strings")
    evaluation_type = record.get("evaluation_type", "general")
    if evaluation_type not in {"general", "translation"}:
        errors.append(f"{prefix}: evaluation_type must be 'general' or 'translation'")
    if evaluation_type == "translation":
        rubric = record.get("translation_rubric")
        if not isinstance(rubric, list) or not rubric or any(not isinstance(item, str) or not item.strip() for item in rubric):
            errors.append(f"{prefix}: translation records require a non-empty translation_rubric")
    if "source" in record:
        source = record["source"]
        if not isinstance(source, dict):
            errors.append(f"{prefix}: 'source' must be an object")
        else:
            for key in SOURCE_REQUIRED:
                if key not in source or not isinstance(source[key], str) or not source[key].strip():
                    errors.append(f"{prefix}: source.{key} must be a non-empty string")
    if "review_status" in record and record["review_status"] not in ALLOWED_REVIEW_STATES:
        errors.append(f"{prefix}: review_status must be one of {sorted(ALLOWED_REVIEW_STATES)}")
    if record.get("review_status") == "approved":
        if not isinstance(record.get("review_notes"), str) or not record["review_notes"].strip():
            errors.append(f"{prefix}: approved records require non-empty review_notes")
        reviewer_id = record.get("reviewer_id")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            errors.append(f"{prefix}: approved records require a non-empty reviewer_id (use a non-identifying alias)")
        reviewed_at = record.get("reviewed_at")
        if not isinstance(reviewed_at, str):
            errors.append(f"{prefix}: approved records require reviewed_at in YYYY-MM-DD format")
        else:
            try:
                if date.fromisoformat(reviewed_at).isoformat() != reviewed_at:
                    raise ValueError
            except ValueError:
                errors.append(f"{prefix}: reviewed_at must be a valid YYYY-MM-DD date")
        checklist = record.get("review_checklist")
        required_checks = ("language_quality", "factual_accuracy", "rubric_fit", "privacy", "rights")
        if not isinstance(checklist, dict):
            errors.append(f"{prefix}: approved records require a review_checklist object")
        else:
            for check in required_checks:
                if checklist.get(check) is not True:
                    errors.append(f"{prefix}: approved records require review_checklist.{check} = true")
    return errors


def validate_file(path: Path, require_approved: bool = False) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    languages: Counter[str] = Counter()
    states: Counter[str] = Counter()
    seen_ids: set[str] = set()
    records = 0

    with path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue

            records += 1
            row_errors = validate_record(record, line_number)
            errors.extend(row_errors)
            if isinstance(record, dict):
                item_id = record.get("id")
                if isinstance(item_id, str) and item_id:
                    if item_id in seen_ids:
                        errors.append(f"line {line_number}: duplicate id '{item_id}'")
                    seen_ids.add(item_id)
                language = record.get("language")
                if isinstance(language, str) and LANGUAGE_CODE.fullmatch(language):
                    languages[language] += 1
                status = record.get("review_status")
                if isinstance(status, str):
                    states[status] += 1
                    if require_approved and status != "approved":
                        errors.append(f"line {line_number}: record is not approved (status: {status})")

    if records == 0:
        errors.append("benchmark file contains no records")
    summary = {
        "records": records,
        "languages": dict(sorted(languages.items())),
        "review_status": dict(sorted(states.items())),
        "approved_records": states.get("approved", 0),
    }
    return errors, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to benchmark JSONL")
    parser.add_argument("--require-approved", action="store_true", help="Fail if any record is not approved")
    parser.add_argument("--output", type=Path, help="Optional JSON summary report")
    args = parser.parse_args()

    try:
        errors, summary = validate_file(args.input, require_approved=args.require_approved)
    except (OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Benchmark structure: valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
