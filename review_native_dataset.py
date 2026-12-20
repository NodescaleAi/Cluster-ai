"""Export a human-review sheet and apply explicit review decisions to native data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = [
    "example_id", "language", "conversation", "proposed_topics", "decision", "topic_tags_checked", "correctness_checked",
    "privacy_checked", "safety_checked", "language_checked", "rights_confirmed",
    "reviewer_notes",
]
YES = {"yes", "y", "true"}


def load_records(path: Path) -> list[dict]:
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
            raise ValueError(f"line {line_no}: invalid record or metadata")
        records.append(record)
    ids = [r["metadata"].get("example_id") for r in records]
    if any(not isinstance(x, str) or not x for x in ids) or len(ids) != len(set(ids)):
        raise ValueError("Every record must have a unique, non-empty metadata.example_id.")
    return records


def export_review_sheet(source: Path, destination: Path) -> int:
    records = load_records(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            metadata = record["metadata"]
            conversation = "\n".join(
                f'{message["role"].upper()}: {message["content"]}'
                for message in record.get("messages", [])
            )
            writer.writerow({
                "example_id": metadata["example_id"],
                "language": metadata.get("language", ""),
                "conversation": conversation,
                "proposed_topics": ";".join(metadata.get("topic_tags", [])),
                "topic_tags_checked": "",
                "decision": "",
                "correctness_checked": "",
                "privacy_checked": "",
                "safety_checked": "",
                "language_checked": "",
                "rights_confirmed": "",
                "reviewer_notes": "",
            })
    return len(records)


def apply_review_sheet(source: Path, sheet: Path, destination: Path) -> int:
    records = load_records(source)
    by_id = {r["metadata"]["example_id"]: r for r in records}
    with sheet.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = set(FIELDS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError("Review sheet missing columns: " + ", ".join(sorted(missing_columns)))
        decisions = {}
        for row_no, row in enumerate(reader, 2):
            example_id = row.get("example_id", "").strip()
            if example_id not in by_id:
                raise ValueError(f"row {row_no}: unknown example_id {example_id!r}")
            if example_id in decisions:
                raise ValueError(f"row {row_no}: duplicate review for {example_id}")
            decision = row.get("decision", "").strip().lower()
            if decision not in {"approve", "reject"}:
                raise ValueError(f"row {row_no}: decision must be approve or reject")
            if decision == "approve":
                failed = [key for key in (
                    "topic_tags_checked", "correctness_checked", "privacy_checked", "safety_checked",
                    "language_checked", "rights_confirmed"
                ) if row.get(key, "").strip().lower() not in YES]
                if failed:
                    raise ValueError(
                        f"row {row_no}: cannot approve {example_id}; confirm: " + ", ".join(failed)
                    )
            decisions[example_id] = (decision, row.get("reviewer_notes", "").strip())

    if set(decisions) != set(by_id):
        missing = sorted(set(by_id) - set(decisions))
        raise ValueError("Every example must be reviewed exactly once; missing: " + ", ".join(missing))

    for example_id, (decision, notes) in decisions.items():
        metadata = by_id[example_id]["metadata"]
        metadata["review_status"] = "approved" if decision == "approve" else "rejected"
        metadata["review_notes"] = notes
        metadata["topic_tag_status"] = "human_reviewed" if decision == "approve" else "not_approved"
        metadata["review_checklist"] = {
            "topic_tags": decision == "approve",
            "correctness": decision == "approve",
            "privacy": decision == "approve",
            "safety": decision == "approve",
            "language_quality": decision == "approve",
            "rights": decision == "approve",
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sum(1 for decision, _ in decisions.values() if decision == "approve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Create a CSV review sheet")
    export.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    export.add_argument("--output", type=Path, default=Path("artifacts/native_review_sheet.csv"))
    apply = sub.add_parser("apply", help="Apply a completed CSV to a new JSONL file")
    apply.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    apply.add_argument("--sheet", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input dataset not found: {args.input}")
    try:
        if args.command == "export":
            count = export_review_sheet(args.input, args.output)
            print(f"Exported {count} examples to {args.output}")
        else:
            if not args.sheet.is_file():
                parser.error(f"Review sheet not found: {args.sheet}")
            count = apply_review_sheet(args.input, args.sheet, args.output)
            print(f"Applied review decisions. Approved: {count}; total: {len(load_records(args.output))}")
            print("Review decisions are declarations; verify the review and rights evidence independently.")
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
