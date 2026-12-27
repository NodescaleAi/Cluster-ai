"""Convert completed contributor CSV rows into pending native JSONL records.

This tool never approves data. It emits a separate combined dataset and checks
structure, declared provenance, duplicate content, IDs, language/script pairing,
and required contributor declarations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from validate_conversation_dataset import validate_record

DATASET_ID = "cluster-native-v1"
SOURCE_PREFIX = "Original contributor-authored content submitted specifically for Cluster AI"
ALLOWED_TOPICS = {
    "ai_fundamentals", "dataset_governance", "training_evaluation",
    "language_tokenization", "software_engineering", "assistant_behavior",
}
LANGUAGE_SCRIPTS = {
    "en": "Latin",
    "hi": "Devanagari",
    "hinglish": "Latin",
}
ALLOWED_PERMISSION = {
    "created_by_contributor", "written_permission", "explicit_informed_consent",
}
REQUIRED_COLUMNS = {
    "slot_id", "language", "writing_script", "topic", "question", "answer",
    "contributor_id", "permission_basis", "rights_statement", "source_notes",
    "consent_evidence_type", "consent_evidence_reference", "consent_scope",
    "consent_recorded_at_utc",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {line_no}: invalid JSON: {exc.msg}") from exc
        errors, _ = validate_record(item, require_approved=False)
        if errors:
            raise ValueError(f"{path}: line {line_no}: " + "; ".join(errors))
        records.append(item)
    return records


def convert_rows(sheet: Path, *, existing: Path | None = None) -> list[dict[str, Any]]:
    current = read_jsonl(existing) if existing else []
    ids = {}
    hashes = {}
    for record in current:
        example_id = record.get("metadata", {}).get("example_id")
        _, digest = validate_record(record, require_approved=False)
        if example_id and digest:
            if example_id in ids and ids[example_id] != digest:
                raise ValueError(f"existing dataset contains conflicting example ID {example_id!r}")
            ids[example_id] = digest
            hashes[digest] = example_id

    converted = []
    with sheet.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Contribution sheet missing columns: " + ", ".join(sorted(missing)))
        for row_no, row in enumerate(reader, 2):
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not question and not answer:
                continue  # untouched template slot
            required = ("slot_id", "language", "writing_script", "topic",
                        "contributor_id", "permission_basis", "rights_statement", "source_notes")
            blank = [key for key in required if not (row.get(key) or "").strip()]
            if blank or not question or not answer:
                raise ValueError(f"row {row_no}: incomplete contribution fields: {', '.join(blank + ([ 'question' ] if not question else []) + ([ 'answer' ] if not answer else []))}")
            language = row["language"].strip().lower()
            script = row["writing_script"].strip()
            if language not in LANGUAGE_SCRIPTS or LANGUAGE_SCRIPTS[language] != script:
                raise ValueError(f"row {row_no}: unsupported language/script pairing {language!r}/{script!r}")
            topic = row["topic"].strip()
            if topic not in ALLOWED_TOPICS:
                raise ValueError(f"row {row_no}: unsupported topic {topic!r}")
            permission = row["permission_basis"].strip()
            if permission not in ALLOWED_PERMISSION:
                raise ValueError(f"row {row_no}: unsupported permission_basis {permission!r}")
            example_id = "contrib-" + row["slot_id"].strip()
            record = {
                "metadata": {
                    "dataset_id": DATASET_ID,
                    "example_id": example_id,
                    "source": SOURCE_PREFIX,
                    "author": row["contributor_id"].strip(),
                    "license": "Contributor rights declaration recorded; project redistribution license pending owner decision",
                    "permission_basis": permission,
                    "rights_statement": row["rights_statement"].strip(),
                    **({"consent_evidence": {
                        "evidence_type": row["consent_evidence_type"].strip(),
                        "evidence_reference": row["consent_evidence_reference"].strip(),
                        "scope": row["consent_scope"].strip(),
                        "recorded_at_utc": row["consent_recorded_at_utc"].strip(),
                    }} if permission == "explicit_informed_consent" else {}),
                    "source_notes": row["source_notes"].strip(),
                    "review_status": "pending_human_review",
                    "language": language,
                    "writing_script": script,
                    "topic_tags": [topic],
                    "topic_tag_status": "proposed_pending_human_review",
                },
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            }
            errors, digest = validate_record(record, require_approved=False)
            if errors:
                raise ValueError(f"row {row_no}: " + "; ".join(errors))
            if example_id in ids:
                if ids[example_id] == digest:
                    # Re-importing the exact same slot/content is a safe no-op.
                    continue
                raise ValueError(f"row {row_no}: example ID {example_id!r} already exists with different content")
            if digest in hashes:
                raise ValueError(
                    f"row {row_no}: duplicate conversation content already belongs to {hashes[digest]!r}"
                )
            ids[example_id] = digest
            hashes[digest] = example_id
            converted.append(record)
    return current + converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--existing", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, required=True,
                        help="Write a new combined JSONL file; never overwrites the input.")
    args = parser.parse_args()
    if not args.sheet.is_file():
        parser.error(f"Contribution sheet not found: {args.sheet}")
    if args.output.resolve() in {args.sheet.resolve(), args.existing.resolve()}:
        parser.error("Output must be a separate file; source files are never overwritten.")
    try:
        records = convert_rows(args.sheet, existing=args.existing)
    except (OSError, UnicodeError, csv.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} total records; new contributions: {len(records) - len(read_jsonl(args.existing))}")
    print("All imported contributions remain pending_human_review; training is not authorized.")


if __name__ == "__main__":
    main()
