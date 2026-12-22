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
    "created_by_contributor", "public_domain", "license_permits_training",
    "written_permission", "explicit_informed_consent", "ai_generated_original_draft",
}
UNRESOLVED_RIGHTS_MARKERS = ("pending", "undecided", "decision required", "not yet determined")


def _has_unresolved_rights_decision(license_value: object) -> bool:
    if not isinstance(license_value, str) or not license_value.strip():
        return True
    return any(marker in license_value.casefold() for marker in UNRESOLVED_RIGHTS_MARKERS)


def _valid_utc(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _valid_review_audit(value: object) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("reviewer_alias"), str) and bool(value["reviewer_alias"].strip())
        and isinstance(value.get("decision_reason"), str) and bool(value["decision_reason"].strip())
        and value.get("decision") == "approve"
        and _valid_utc(value.get("reviewed_at_utc"))
    )


def _valid_content_review_audit(value: object) -> bool:
    return (
        isinstance(value, dict)
        and value.get("decision") in {"approve", "reject"}
        and isinstance(value.get("reviewer_alias"), str) and bool(value["reviewer_alias"].strip())
        and isinstance(value.get("decision_reason"), str) and bool(value["decision_reason"].strip())
        and _valid_utc(value.get("reviewed_at_utc"))
    )


def _valid_rights_review(value: object) -> bool:
    return (
        isinstance(value, dict)
        and value.get("status") == "cleared_by_human_declaration"
        and value.get("basis") in {
            "created_by_contributor", "public_domain", "license_permits_training",
            "written_permission", "explicit_informed_consent",
        }
        and all(isinstance(value.get(key), str) and value[key].strip() for key in (
            "evidence_reference", "permitted_scope", "reviewer_alias"
        ))
        and _valid_utc(value.get("reviewed_at_utc"))
    )


def _eligibility_blockers(metadata: dict, source: object) -> list[str]:
    blockers = []
    if metadata.get("review_status") != "approved":
        blockers.append("overall_review_not_approved")
    checklist = metadata.get("review_checklist")
    if not isinstance(checklist, dict):
        checklist = {}
    missing = [key for key in REQUIRED_REVIEW_CHECKS if checklist.get(key) is not True]
    if missing:
        blockers.append("review_checks_missing:" + ",".join(missing))
    if not _valid_review_audit(metadata.get("review_audit")):
        blockers.append("valid_overall_review_audit_missing")
    if not isinstance(metadata.get("topic_tags"), list) or not any(
        isinstance(tag, str) and tag.strip() for tag in metadata.get("topic_tags", [])
    ):
        blockers.append("topic_tags_missing")
    if metadata.get("topic_tag_status") != "human_reviewed":
        blockers.append("topic_tags_not_human_reviewed")
    if _has_unresolved_rights_decision(metadata.get("license")):
        blockers.append("rights_or_license_unresolved")
    ai_generated = isinstance(source, str) and (
        source.startswith(NATIVE_SOURCE_PREFIXES[2]) or source.startswith(NATIVE_SOURCE_PREFIXES[3])
    )
    if ai_generated and not _valid_rights_review(metadata.get("rights_review")):
        blockers.append("independent_rights_evidence_missing")
    return blockers


def audit_file(path: Path) -> dict:
    errors = []
    seen = set()
    languages = Counter()
    statuses = Counter()
    content_review_statuses = Counter()
    licenses = Counter()
    permission_bases = Counter()
    unresolved_rights_records = 0
    dataset_ids = set()
    eligible_ids = []
    ineligible_records = []
    total = 0

    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        total += 1
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
            ineligible_records.append({"line": line_number, "example_id": None, "blockers": ["invalid_json"]})
            continue

        record_errors, digest = validate_record(record, require_approved=False)
        errors.extend(f"line {line_number}: {error}" for error in record_errors)
        metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
        if not isinstance(metadata, dict):
            errors.append(f"line {line_number}: metadata must be an object")
            ineligible_records.append({"line": line_number, "example_id": None, "blockers": ["metadata_invalid"]})
            continue

        example_id = metadata.get("example_id")
        dataset_id = metadata.get("dataset_id")
        allowed_dataset_ids = {
            NATIVE_DATASET_ID, "cluster-native-v2-candidates",
            "cluster-native-v3-dialogue-candidates", "cluster-native-v4-dialogue-candidates",
        }
        if dataset_id not in allowed_dataset_ids:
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
        content_status = str(metadata.get("content_review_status", "not_reviewed"))
        content_review_statuses[content_status] += 1
        if content_status in {"approved", "rejected"}:
            content_checklist = metadata.get("content_review_checklist")
            if not isinstance(content_checklist, dict):
                content_checklist = {}
            missing_content = [
                key for key in REQUIRED_CONTENT_REVIEW_CHECKS
                if content_checklist.get(key) is not True
            ]
            if missing_content:
                errors.append(
                    f"line {line_number}: content review is marked {content_status} but checklist is incomplete: "
                    + ", ".join(missing_content)
                )
            if content_checklist.get("rights") is not False:
                errors.append(f"line {line_number}: content review must keep rights as a separate gate (rights must be false)")
            if not _valid_content_review_audit(metadata.get("content_review_audit")):
                errors.append(f"line {line_number}: content review status requires a valid content_review_audit")

        if status == "approved":
            is_ai_generated = isinstance(source, str) and (
                source.startswith(NATIVE_SOURCE_PREFIXES[2]) or source.startswith(NATIVE_SOURCE_PREFIXES[3])
            )
            if is_ai_generated and not _valid_rights_review(metadata.get("rights_review")):
                errors.append(f"line {line_number}: AI-generated candidate approval requires documented rights basis, evidence reference, permitted scope, reviewer, and UTC timestamp")
            if _has_unresolved_rights_decision(license_value):
                errors.append(f"line {line_number}: approved record has an unresolved license/rights decision")
            checklist = metadata.get("review_checklist", {})
            if not isinstance(checklist, dict):
                checklist = {}
            missing = [key for key in REQUIRED_REVIEW_CHECKS if checklist.get(key) is not True]
            if missing:
                errors.append(f"line {line_number}: approved record missing explicit review checks: {', '.join(missing)}")
            if not _valid_review_audit(metadata.get("review_audit")):
                errors.append(f"line {line_number}: approved record missing valid reviewer alias, UTC timestamp, approval decision, or decision reason")
            tags = metadata.get("topic_tags")
            if not isinstance(tags, list) or not any(isinstance(tag, str) and tag.strip() for tag in tags):
                errors.append(f"line {line_number}: approved record must have non-empty topic_tags")
            if metadata.get("topic_tag_status") != "human_reviewed":
                errors.append(f"line {line_number}: approved record topic tags are not human_reviewed")

        blockers = _eligibility_blockers(metadata, source)
        if not blockers and not record_errors:
            eligible_ids.append(example_id)
        else:
            ineligible_records.append({
                "line": line_number,
                "example_id": example_id,
                "blockers": blockers or ["dataset_record_validation_failed"],
            })

        if digest:
            if digest in seen:
                errors.append(f"line {line_number}: duplicate conversation")
            seen.add(digest)

    if len(dataset_ids) > 1:
        errors.append("dataset file mixes multiple dataset_id values; audit each dataset separately")
    approved = statuses.get("approved", 0)
    pending = total - approved
    passed = total > 0 and not errors
    training_ready = passed and len(eligible_ids) == total and unresolved_rights_records == 0
    return {
        "dataset_id": next(iter(dataset_ids)) if len(dataset_ids) == 1 else None,
        "path": str(path),
        "total_records": total,
        "unique_records": len(seen),
        "language_counts": dict(sorted(languages.items())),
        "review_status_counts": dict(sorted(statuses.items())),
        "content_review_status_counts": dict(sorted(content_review_statuses.items())),
        "license_counts": dict(sorted(licenses.items())),
        "permission_basis_counts": dict(sorted(permission_bases.items())),
        "unresolved_rights_records": unresolved_rights_records,
        "approved_records": approved,
        "pending_or_unapproved_records": pending,
        "training_eligible_records": len(eligible_ids),
        "training_ineligible_records": len(ineligible_records),
        "training_eligible_example_ids": eligible_ids,
        "training_ineligible_details": ineligible_records,
        "errors": errors,
        "passed": passed,
        "training_ready": training_ready,
        "note": (
            "A record is training-eligible only when its overall review, required checklist, "
            "review audit, human-reviewed topic tags, and rights/license gates all pass. "
            "Content approval alone never makes a record training-eligible. "
            "Declared rights metadata is not independent legal verification."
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
