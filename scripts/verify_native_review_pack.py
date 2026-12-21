"""Verify the exported human-review CSV is complete and contains no decisions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from review_native_dataset import FIELDS, load_records

REVIEW_FIELDS = (
    "decision", "topic_tags_checked", "correctness_checked", "privacy_checked",
    "safety_checked", "language_checked", "rights_confirmed", "reviewer_notes",
    "rights_independently_verified", "rights_basis", "rights_evidence_ref",
    "rights_scope", "rights_reviewer_alias", "rights_reviewed_at_utc",
)


def expected_conversation(record: dict) -> str:
    return "\n".join(
        f'{message["role"].upper()}: {message["content"]}'
        for message in record.get("messages", [])
    )


def verify_review_pack(source: Path, sheet: Path) -> dict:
    records = load_records(source)
    expected = {r["metadata"]["example_id"]: r for r in records}
    with sheet.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError("Review CSV columns do not match the required schema.")
        rows = list(reader)

    found = {}
    for line_no, row in enumerate(rows, 2):
        example_id = (row.get("example_id") or "").strip()
        if example_id not in expected:
            raise ValueError(f"row {line_no}: unknown example_id {example_id!r}")
        if example_id in found:
            raise ValueError(f"row {line_no}: duplicate example_id {example_id!r}")
        record = expected[example_id]
        metadata = record["metadata"]
        if row.get("language", "") != metadata.get("language", ""):
            raise ValueError(f"row {line_no}: language mismatch for {example_id}")
        if row.get("conversation", "") != expected_conversation(record):
            raise ValueError(f"row {line_no}: conversation mismatch for {example_id}")
        if row.get("proposed_topics", "") != ";".join(metadata.get("topic_tags", [])):
            raise ValueError(f"row {line_no}: topic mismatch for {example_id}")
        for field in REVIEW_FIELDS:
            if (row.get(field) or "").strip():
                raise ValueError(
                    f"row {line_no}: {field} must be blank in an unreviewed export"
                )
        found[example_id] = True

    missing = sorted(set(expected) - set(found))
    if missing:
        raise ValueError("Review CSV is missing records: " + ", ".join(missing))
    return {"verified": True, "record_count": len(expected), "decisions_present": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--sheet", type=Path, default=Path("artifacts/native_review_sheet.csv"))
    args = parser.parse_args()
    try:
        report = verify_review_pack(args.input, args.sheet)
    except (OSError, UnicodeError, csv.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        "NATIVE_REVIEW_PACK=PASS "
        f"RECORDS={report['record_count']} "
        f"DECISIONS_PRESENT={report['decisions_present']}"
    )


if __name__ == "__main__":
    main()
