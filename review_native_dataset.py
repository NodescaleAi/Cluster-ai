"""Export a human-review sheet and apply explicit, auditable decisions to native data."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

FIELDS = [
    "example_id", "language", "conversation", "proposed_topics", "decision",
    "topic_tags_checked", "correctness_checked", "privacy_checked", "safety_checked",
    "language_checked", "rights_confirmed", "reviewer_alias", "reviewed_at_utc",
    "decision_reason", "reviewer_notes", "rights_independently_verified", "rights_basis", "rights_evidence_ref",
    "rights_scope", "rights_reviewer_alias", "rights_reviewed_at_utc",
]
YES = {"yes", "y", "true"}
CHECKS = (
    "topic_tags_checked", "correctness_checked", "privacy_checked",
    "safety_checked", "language_checked", "rights_confirmed",
)


def _parse_utc_timestamp(value: str, row_no: int) -> str:
    raw = value.strip()
    if not raw:
        raise ValueError(f"row {row_no}: reviewed_at_utc is required")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"row {row_no}: reviewed_at_utc must be ISO-8601 with a UTC timezone") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"row {row_no}: reviewed_at_utc must include the UTC timezone (+00:00 or Z)")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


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
                "reviewer_alias": "",
                "reviewed_at_utc": "",
                "decision_reason": "",
                "reviewer_notes": "",
                "rights_independently_verified": "",
                "rights_basis": "",
                "rights_evidence_ref": "",
                "rights_scope": "",
                "rights_reviewer_alias": "",
                "rights_reviewed_at_utc": "",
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

            reviewer_alias = row.get("reviewer_alias", "").strip()
            if not reviewer_alias:
                raise ValueError(f"row {row_no}: reviewer_alias is required")
            reviewed_at_utc = _parse_utc_timestamp(row.get("reviewed_at_utc", ""), row_no)
            decision_reason = row.get("decision_reason", "").strip()
            if not decision_reason:
                raise ValueError(f"row {row_no}: decision_reason is required")

            if decision == "approve":
                failed = [key for key in CHECKS if row.get(key, "").strip().lower() not in YES]
                if failed:
                    raise ValueError(
                        f"row {row_no}: cannot approve {example_id}; confirm: " + ", ".join(failed)
                    )
            rights_review = None
            metadata = by_id[example_id]["metadata"]
            if metadata.get("permission_basis") == "ai_generated_original_draft":
                if decision == "approve":
                    if row.get("rights_independently_verified", "").strip().lower() not in YES:
                        raise ValueError(f"row {row_no}: rights_independently_verified must be yes after checking the cited evidence and intended use")
                    rights_basis = row.get("rights_basis", "").strip()
                    if rights_basis not in {"created_by_contributor", "public_domain", "license_permits_training", "written_permission", "explicit_informed_consent"}:
                        raise ValueError(f"row {row_no}: rights_basis must identify a documented non-AI rights basis")
                    evidence_ref = row.get("rights_evidence_ref", "").strip()
                    scope = row.get("rights_scope", "").strip()
                    rights_reviewer = row.get("rights_reviewer_alias", "").strip()
                    if not evidence_ref or not scope or not rights_reviewer:
                        raise ValueError(f"row {row_no}: AI-generated candidate approval requires rights_evidence_ref, rights_scope, and rights_reviewer_alias")
                    rights_reviewed_at = _parse_utc_timestamp(row.get("rights_reviewed_at_utc", ""), row_no)
                    rights_review = {
                        "status": "cleared_by_human_declaration",
                        "basis": rights_basis,
                        "evidence_reference": evidence_ref,
                        "permitted_scope": scope,
                        "reviewer_alias": rights_reviewer,
                        "reviewed_at_utc": rights_reviewed_at,
                    }
                else:
                    rights_review = {"status": "not_cleared", "basis": "", "evidence_reference": "", "permitted_scope": "", "reviewer_alias": "", "reviewed_at_utc": ""}
            decisions[example_id] = {
                "decision": decision,
                "reviewer_alias": reviewer_alias,
                "reviewed_at_utc": reviewed_at_utc,
                "decision_reason": decision_reason,
                "reviewer_notes": row.get("reviewer_notes", "").strip(),
                "rights_review": rights_review,
            }

    if set(decisions) != set(by_id):
        missing = sorted(set(by_id) - set(decisions))
        raise ValueError("Every example must be reviewed exactly once; missing: " + ", ".join(missing))

    for example_id, decision_data in decisions.items():
        metadata = by_id[example_id]["metadata"]
        approved = decision_data["decision"] == "approve"
        metadata["review_status"] = "approved" if approved else "rejected"
        metadata["review_notes"] = decision_data["reviewer_notes"]
        metadata["topic_tag_status"] = "human_reviewed" if approved else "not_approved"
        metadata["review_checklist"] = {
            "topic_tags": approved,
            "correctness": approved,
            "privacy": approved,
            "safety": approved,
            "language_quality": approved,
            "rights": approved,
        }
        if decision_data["rights_review"] is not None:
            metadata["rights_review"] = decision_data["rights_review"]
            if approved and decision_data["rights_review"].get("status") == "cleared_by_human_declaration":
                metadata["permission_basis"] = decision_data["rights_review"]["basis"]
                metadata["license"] = (
                    "Human-declared training permission basis: "
                    + decision_data["rights_review"]["basis"]
                    + "; evidence reference: "
                    + decision_data["rights_review"]["evidence_reference"]
                    + "; permitted scope: "
                    + decision_data["rights_review"]["permitted_scope"]
                )
        metadata["review_audit"] = {
            "reviewer_alias": decision_data["reviewer_alias"],
            "reviewed_at_utc": decision_data["reviewed_at_utc"],
            "decision": decision_data["decision"],
            "decision_reason": decision_data["decision_reason"],
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sum(1 for item in decisions.values() if item["decision"] == "approve")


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
