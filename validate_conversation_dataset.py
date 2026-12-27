"""Validate rights metadata and structure for supervised conversation JSONL.

This checks declared metadata and structural quality only. It does not verify
licenses, consent, factuality, privacy, or language identity independently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant"}
REQUIRED_METADATA = ("dataset_id", "source", "license", "permission_basis", "review_status")
UNRESOLVED_RIGHTS_MARKERS = (
    "pending",
    "undecided",
    "decision required",
    "not yet determined",
)


def _normalized_hash(messages: list[dict[str, Any]]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _has_unresolved_rights_decision(license_value: object) -> bool:
    if not isinstance(license_value, str) or not license_value.strip():
        return True
    normalized = license_value.casefold()
    return any(marker in normalized for marker in UNRESOLVED_RIGHTS_MARKERS)


def validate_record(record: Any, *, require_approved: bool = True) -> tuple[list[str], str | None]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a JSON object"], None
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("metadata must be an object")
        metadata = {}
    for field in REQUIRED_METADATA:
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"metadata.{field} must be a non-empty string")
    if require_approved and metadata.get("review_status") != "approved":
        errors.append("metadata.review_status must be 'approved'")
    if require_approved and _has_unresolved_rights_decision(metadata.get("license")):
        errors.append("metadata.license has an unresolved rights decision")
    if metadata.get("permission_basis") not in {
        "created_by_contributor", "public_domain", "license_permits_training",
        "written_permission", "explicit_informed_consent", "ai_generated_original_draft"
    }:
        errors.append("metadata.permission_basis is not an accepted declared basis")
    if metadata.get("permission_basis") == "explicit_informed_consent":
        evidence = metadata.get("consent_evidence")
        if not isinstance(evidence, dict):
            errors.append("metadata.consent_evidence is required for explicit_informed_consent")
        else:
            for field in ("evidence_type", "evidence_reference", "scope", "recorded_at_utc"):
                value = evidence.get(field)
                if not isinstance(value, str) or not value.strip():
                    errors.append(f"metadata.consent_evidence.{field} must be a non-empty string")
            timestamp = evidence.get("recorded_at_utc")
            if isinstance(timestamp, str) and timestamp.strip():
                from datetime import datetime, timezone
                try:
                    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
                        raise ValueError
                except ValueError:
                    errors.append("metadata.consent_evidence.recorded_at_utc must be an explicit UTC timestamp")

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append("messages must contain at least one user and one assistant turn")
        return errors, None

    roles: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            errors.append(f"messages[{index}] must be an object")
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in ALLOWED_ROLES:
            errors.append(f"messages[{index}].role is unsupported")
            continue
        roles.append(role)
        if not isinstance(content, str) or not content.strip():
            errors.append(f"messages[{index}].content must be a non-empty string")
    if roles and roles[0] == "system":
        roles = roles[1:]
    if not roles or roles[0] != "user":
        errors.append("conversation must start with a user turn (optional system turn may precede it)")
    if roles and roles[-1] != "assistant":
        errors.append("conversation must end with an assistant turn")
    for index in range(1, len(roles)):
        if roles[index] == roles[index - 1]:
            errors.append("user and assistant turns must alternate")
            break
    if not any(message.get("role") == "user" for message in messages if isinstance(message, dict)):
        errors.append("conversation has no user message")
    if not any(message.get("role") == "assistant" for message in messages if isinstance(message, dict)):
        errors.append("conversation has no assistant message")
    return errors, _normalized_hash(messages) if not errors else None


def validate_file(path: Path, *, require_approved: bool = True) -> dict[str, Any]:
    from collections import Counter

    counts = Counter()
    seen: set[str] = set()
    duplicates = 0
    issues: list[dict[str, Any]] = []
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            total += 1
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                counts["rejected"] += 1
                issues.append({"line": line_number, "errors": [f"invalid JSON: {exc.msg}"]})
                continue
            errors, digest = validate_record(record, require_approved=require_approved)
            if digest:
                if digest in seen:
                    duplicates += 1
                    errors.append("duplicate conversation content")
                seen.add(digest)
            if errors:
                counts["rejected"] += 1
                issues.append({"line": line_number, "errors": errors})
            else:
                counts["accepted"] += 1
    return {
        "schema_version": 1,
        "input": path.name,
        "total_records": total,
        "accepted_records": counts["accepted"],
        "rejected_records": counts["rejected"],
        "duplicate_records": duplicates,
        "require_approved": require_approved,
        "passed": total > 0 and counts["rejected"] == 0,
        "issues": issues,
        "limitations": [
            "Declared license, permission, and review metadata are not independently verified.",
            "This validator does not detect all personal data, secrets, harmful content, factual errors, or language mismatches.",
            "Human legal, privacy, safety, and quality review is still required."
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="UTF-8 JSONL conversation dataset")
    parser.add_argument("--output", default="artifacts/conversation_validation.json")
    parser.add_argument("--allow-pending-review", action="store_true",
                        help="Allow non-approved review status for exploratory audits only")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")
    try:
        report = validate_file(source, require_approved=not args.allow_pending_review)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Records: {report['total_records']}; accepted: {report['accepted_records']}; "
          f"rejected: {report['rejected_records']}; duplicates: {report['duplicate_records']}")
    print(f"Passed: {report['passed']}; report: {destination}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
