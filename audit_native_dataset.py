"""Audit native dataset provenance, structure, language labels, rights, and review state."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from validate_conversation_dataset import validate_record
from cluster_ai.language_tags import is_well_formed_language_tag

NATIVE_DATASET_ID = "cluster-native-v1"
NATIVE_SOURCE_PREFIXES = (
    "Original seed conversation authored specifically for the Cluster AI project",
    "Original contributor-authored content submitted specifically for Cluster AI",
    "AI-generated original draft created specifically for the Cluster AI project; requires project-owner review",
    "AI-generated original multi-turn dialogue draft created specifically for the Cluster AI project; requires project-owner review",
)
REQUIRED_REVIEW_CHECKS = ("topic_tags", "correctness", "privacy", "safety", "language_quality", "rights")
REQUIRED_CONTENT_REVIEW_CHECKS = ("topic_tags", "correctness", "privacy", "safety", "language_quality")
ALLOWED_PERMISSION_BASES = {
    "created_by_contributor",
    "public_domain",
    "license_permits_training",
    "written_permission",
    "explicit_informed_consent",
    "ai_generated_original_draft",
}
UNRESOLVED_RIGHTS_MARKERS = ("pending", "undecided", "decision required", "not yet determined")


def _has_unresolved_rights_decision(license_value: object) -> bool:
    if not isinstance(license_value, str) or not license_value.strip():
        return True
    normalized = license_value.casefold()
    return any(marker in normalized for marker in UNRESOLVED_RIGHTS_MARKERS)


def _valid_review_audit(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    alias = value.get("reviewer_alias")
    reason = value.get("decision_reason")
    timestamp = value.get("reviewed_at_utc")
    if not isinstance(alias, str) or not alias.strip():
        return False
    if not isinstance(reason, str) or not reason.strip():
        return False
    if value.get("decision") != "approve":
        return False
    if not isinstance(timestamp, str) or not timestamp.strip():
        return False
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _valid_content_review_audit(value: object) -> bool:
    if not isinstance(value, dict) or value.get("decision") not in {"approve", "reject"}:
        return False
    for key in ("reviewer_alias", "decision_reason", "reviewed_at_utc"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            return False
    try:
        parsed = datetime.fromisoformat(value["reviewed_at_utc"].replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _valid_rights_review(value: object) -> bool:
    if not isinstance(value, dict) or value.get("status") != "cleared_by_human_declaration":
        return False
    if value.get("basis") not in {
        "created_by_contributor", "public_domain", "license_permits_training",
        "written_permission", "explicit_informed_consent",
    }:
        return False
    for key in ("evidence_reference", "permitted_scope", "reviewer_alias", "reviewed_at_utc"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            return False
    try:
        parsed = datetime.fromisoformat(value["reviewed_at_utc"].replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def audit_file(path: Path) -> dict:
    errors = []
    seen = set()
    languages = Counter()
    statuses = Counter()
    licenses = Counter()
    permission_bases = Counter()
    unresolved_rights_records = 0
    dataset_ids = set()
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
        if not isinstance(metadata, dict):
            errors.append(f"line {line_number}: metadata must be an object")
            continue
        dataset_id = metadata.get("dataset_id")
        if dataset_id not in {NATIVE_DATASET_ID, "cluster-native-v2-candidates", "cluster-native-v3-dialogue-candidates", "cluster-native-v4-dialogue-candidates"}:
            errors.append(f"line {line_number}: unexpected dataset_id")
        else:
            dataset_ids.add(dataset_id)
        source = metadata.get("source", "")
        if not isinstance(source, str) or not source.startswith(NATIVE_SOURCE_PREFIXES):
            errors.append(f"line {line_number}: source is not marked as original Cluster AI content")
        author = metadata.get("author")
        if not isinstance(author, str) or not author.strip():
            errors.append(f"line {line_number}: metadata.author attribution is required")
        if isinstance(source, str) and source.startswith(NATIVE_SOURCE_PREFIXES[1]):
            source_notes = metadata.get("source_notes")
            if not isinstance(source_notes, str) or not source_notes.strip():
                errors.append(f"line {line_number}: contributor source_notes attribution is required")
        permission_basis = metadata.get("permission_basis")
        if permission_basis not in ALLOWED_PERMISSION_BASES:
            errors.append(f"line {line_number}: unsupported permission_basis")
        else:
            permission_bases[str(permission_basis)] += 1

        license_value = metadata.get("license")
        if isinstance(license_value, str) and license_value.strip():
            licenses[license_value] += 1
        if _has_unresolved_rights_decision(license_value):
            unresolved_rights_records += 1

        language = metadata.get("language")
        if not isinstance(language, str) or not language.strip():
            errors.append(f"line {line_number}: metadata.language must be non-empty")
        else:
            languages[language] += 1
            if not is_well_formed_language_tag(language):
                errors.append(f"line {line_number}: metadata.language is not a well-formed BCP 47 syntax tag")

        status = str(metadata.get("review_status", "missing"))
        statuses[status] += 1
        if status == "approved":
            is_ai_generated_source = isinstance(source, str) and (source.startswith(NATIVE_SOURCE_PREFIXES[2]) or source.startswith(NATIVE_SOURCE_PREFIXES[3]))
            if is_ai_generated_source and not _valid_rights_review(metadata.get("rights_review")):
                errors.append(f"line {line_number}: AI-generated candidate approval requires documented rights basis, evidence reference, permitted scope, reviewer, and UTC timestamp")
            if _has_unresolved_rights_decision(license_value):
                errors.append(f"line {line_number}: approved record has an unresolved license/rights decision")
            checklist = metadata.get("review_checklist", {})
            if not isinstance(checklist, dict):
                checklist = {}
            missing = [key for key in REQUIRED_REVIEW_CHECKS if checklist.get(key) is not True]
            if missing:
                errors.append(
                    f"line {line_number}: approved record missing explicit review checks: {', '.join(missing)}"
                )
            if not _valid_review_audit(metadata.get("review_audit")):
                errors.append(
                    f"line {line_number}: approved record missing valid reviewer alias, UTC timestamp, "
                    "approval decision, or decision reason"
                )
            tags = metadata.get("topic_tags")
            if not isinstance(tags, list) or not any(isinstance(tag, str) and tag.strip() for tag in tags):
                errors.append(f"line {line_number}: approved record must have non-empty topic_tags")
            if metadata.get("topic_tag_status") != "human_reviewed":
                errors.append(f"line {line_number}: approved record topic tags are not human_reviewed")
        if digest:
            if digest in seen:
                errors.append(f"line {line_number}: duplicate conversation")
            seen.add(digest)

    if len(dataset_ids) > 1:
        errors.append("dataset file mixes multiple dataset_id values; audit each dataset separately")
    approved = statuses.get("approved", 0)
    pending = total - approved
    return {
        "dataset_id": next(iter(dataset_ids)) if len(dataset_ids) == 1 else None,
        "path": str(path),
        "total_records": total,
        "unique_records": len(seen),
        "language_counts": dict(sorted(languages.items())),
        "review_status_counts": dict(sorted(statuses.items())),\n        "content_review_status_counts": dict(sorted(content_review_statuses.items())),
        "license_counts": dict(sorted(licenses.items())),
        "permission_basis_counts": dict(sorted(permission_bases.items())),
        "unresolved_rights_records": unresolved_rights_records,
        "approved_records": approved,
        "pending_or_unapproved_records": pending,
        "errors": errors,
        "passed": total > 0 and not errors,
        "training_ready": total > 0 and not errors and pending == 0 and unresolved_rights_records == 0,
        "note": (
            "Training readiness requires explicit human review checklist evidence, a reviewer alias, "
            "UTC decision timestamp and reason, reviewed topic tags, no pending or rejected records, "
            "and a resolved license/rights decision for every record. Declared metadata is not independent "
            "legal verification."
        ),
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
