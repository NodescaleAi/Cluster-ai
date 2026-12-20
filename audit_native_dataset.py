"""Audit native dataset provenance, structure, language labels, and review state."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from validate_conversation_dataset import validate_record

NATIVE_DATASET_ID = "cluster-native-v1"
NATIVE_SOURCE_PREFIXES = (
    "Original seed conversation authored specifically for the Cluster AI project",
    "Original contributor-authored content submitted specifically for Cluster AI",
)
REQUIRED_REVIEW_CHECKS = (\n    "topic_tags", "correctness", "privacy", "safety", "language_quality", "rights"\n)\n\nALLOWED_PERMISSION_BASES = {
    "created_by_contributor",
    "public_domain",
    "license_permits_training",
    "written_permission",
    "explicit_informed_consent",
}


def audit_file(path: Path) -> dict:
    errors = []
    seen = set()
    languages = Counter()
    statuses = Counter()
    total = 0

    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        total += 1
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
            continue

        record_errors, digest = validate_record(record, require_approved=False)
        errors.extend(f"line {line_number}: {error}" for error in record_errors)
        metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
        if metadata.get("dataset_id") != NATIVE_DATASET_ID:
            errors.append(f"line {line_number}: unexpected dataset_id")
        source = metadata.get("source", "")
        if not isinstance(source, str) or not source.startswith(NATIVE_SOURCE_PREFIXES):
            errors.append(f"line {line_number}: source is not marked as original Cluster AI content")
        if metadata.get("permission_basis") not in ALLOWED_PERMISSION_BASES:
            errors.append(f"line {line_number}: unsupported permission_basis")
        language = metadata.get("language")
        if not isinstance(language, str) or not language.strip():
            errors.append(f"line {line_number}: metadata.language must be non-empty")
        else:
            languages[language] += 1
        statuses[str(metadata.get("review_status", "missing"))] += 1
        if digest:
            if digest in seen:
                errors.append(f"line {line_number}: duplicate conversation")
            seen.add(digest)

    approved = statuses.get("approved", 0)
    pending = total - approved
    return {
        "dataset_id": NATIVE_DATASET_ID,
        "path": str(path),
        "total_records": total,
        "unique_records": len(seen),
        "language_counts": dict(sorted(languages.items())),
        "review_status_counts": dict(sorted(statuses.items())),
        "approved_records": approved,
        "pending_or_unapproved_records": pending,
        "errors": errors,
        "passed": total > 0 and not errors,
        "training_ready": total > 0 and not errors and pending == 0 and not approval_errors,
        "note": "Structural/provenance declarations are checked; human review is still required for correctness, privacy, safety, and rights.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_dataset_audit.json"))
    parser.add_argument("--require-training-ready", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    report = audit_file(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"] or (args.require_training_ready and not report["training_ready"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
