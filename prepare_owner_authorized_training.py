"""Prepare a local internal-training copy from the project's owner-reviewed v1 seeds.

This migration preserves the source dataset and only accepts the original project
seed records carrying the existing project-owner approval and internal-only scope.
It does not clear contributor/third-party records or authorize public distribution.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rights_evidence_registry import build_registry

CONTENT_CHECKS = ("topic_tags", "correctness", "privacy", "safety", "language_quality")
SOURCE_PREFIX = "Original seed conversation authored specifically for the Cluster AI project"
OWNER = "Cluster AI project seed content"


def prepare(source: Path, output: Path, registry_path: Path) -> tuple[int, int]:
    records = []
    for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        metadata = record.get("metadata", {})
        license_text = str(metadata.get("license", "")).casefold()
        audit = metadata.get("review_audit", {})
        checklist = metadata.get("review_checklist", {})
        allowed = (
            str(metadata.get("source", "")).startswith(SOURCE_PREFIX)
            and metadata.get("author") == OWNER
            and "project-owner authorization" in license_text
            and "internal cluster ai training only" in license_text
            and metadata.get("review_status") == "approved"
            and audit.get("reviewer_alias") in {"project_owner", "project-owner", "owner"}
            and audit.get("decision") == "approve"
            and all(checklist.get(key) is True for key in CONTENT_CHECKS)
            and isinstance(audit.get("reviewed_at_utc"), str)
            and bool(audit["reviewed_at_utc"].strip())
        )
        if not allowed:
            raise ValueError(f"line {line_number}: record lacks the existing project-owner internal-training approval")

        migrated = copy.deepcopy(record)
        metadata = migrated["metadata"]
        metadata["content_review_status"] = "approved"
        metadata["content_review_checklist"] = {key: True for key in CONTENT_CHECKS}
        metadata["content_review_checklist"]["rights"] = False
        metadata["content_review_audit"] = {
            "reviewer_alias": audit["reviewer_alias"],
            "reviewed_at_utc": audit["reviewed_at_utc"],
            "decision": "approve",
            "decision_reason": audit["decision_reason"],
        }
        metadata["consent_evidence"] = {
            "evidence_type": "project_owner_internal_training_authorization",
            "evidence_reference": f"{source}#{metadata['example_id']}:metadata.review_audit",
            "scope": "internal_training_only",
            "recorded_at_utc": audit["reviewed_at_utc"],
        }
        records.append(migrated)

    if not records:
        raise ValueError("No approved project-owner seed records found.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")

    registry = build_registry(output)
    for entry, record in zip(registry["records"], records):
        audit = record["metadata"]["review_audit"]
        evidence_id = f"owner-auth-{entry['example_id']}"
        entry["rights_state"] = "owner_authorized_internal_training"
        entry["evidence"] = [{
            "evidence_id": evidence_id,
            "evidence_type": "project_owner_authorization",
            "reference": record["metadata"]["consent_evidence"]["evidence_reference"],
            "recorded_at_utc": audit["reviewed_at_utc"],
            "description": "Existing project-owner approval authorizes internal training only; public release and redistribution are excluded.",
        }]
        entry["permitted_scopes"] = ["internal_training"]
        entry["review"] = {
            "reviewer_name": audit["reviewer_alias"],
            "reviewer_role": "project owner",
            "reviewer_relationship": "project_owner",
            "reviewed_at_utc": audit["reviewed_at_utc"],
            "decision": "approve",
            "rationale": audit["decision_reason"],
            "evidence_references_reviewed": [evidence_id],
        }
        entry["restrictions_or_notes"] = "Internal training only. No dataset redistribution or public model-weight release authorized."
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(records), len(registry["records"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/native/cluster_native_v1.training.jsonl"))
    parser.add_argument("--rights-registry", type=Path, default=Path("artifacts/rights_registry_v1.json"))
    args = parser.parse_args()
    try:
        records, entries = prepare(args.input, args.output, args.rights_registry)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Prepared local internal-training copy: {records} records; rights registry entries: {entries}")
    print("Scope: internal_training only; dataset and weights are not cleared for public release.")


if __name__ == "__main__":
    main()
