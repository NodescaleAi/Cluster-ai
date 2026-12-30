"""Materialize the recorded owner authorization for original v1 seed data.

This does not grant new rights or approve arbitrary data. It only converts the
existing, explicit per-record project-owner authorization metadata into the
registry format already required by the fail-closed training preflight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rights_evidence_registry import _canonical_record_hash, load_dataset

EXPECTED_SOURCE = "Original seed conversation authored specifically for the Cluster AI project"
EXPECTED_AUTHOR = "Cluster AI project seed content"


def build_authorized_registry(dataset_path: Path) -> dict:
    dataset_id, records = load_dataset(dataset_path)
    entries = []
    for record in records:
        metadata = record["metadata"]
        audit = metadata.get("review_audit", {})
        checklist = metadata.get("review_checklist", {})
        license_text = str(metadata.get("license", "")).casefold()
        if not metadata.get("source", "").startswith(EXPECTED_SOURCE):
            raise ValueError(f'{metadata["example_id"]}: source is not an original project seed')
        if metadata.get("author") != EXPECTED_AUTHOR:
            raise ValueError(f'{metadata["example_id"]}: unexpected author/origin')
        if "project-owner authorization" not in license_text or "internal cluster ai training only" not in license_text:
            raise ValueError(f'{metadata["example_id"]}: explicit internal-training authorization missing')
        if metadata.get("review_status") != "approved" or audit.get("decision") != "approve":
            raise ValueError(f'{metadata["example_id"]}: owner content approval is not recorded')
        if audit.get("reviewer_alias") not in {"project_owner", "project-owner", "owner"}:
            raise ValueError(f'{metadata["example_id"]}: project-owner review is not recorded')
        if checklist.get("rights") is not True:
            raise ValueError(f'{metadata["example_id"]}: rights checklist is not approved')
        reviewed_at = audit.get("reviewed_at_utc")
        if not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f'{metadata["example_id"]}: owner review timestamp missing')
        evidence_id = "recorded-owner-authorization:" + metadata["example_id"]
        rationale = audit.get("decision_reason") or "Recorded project-owner authorization for internal Cluster AI training only."
        entries.append({
            "example_id": metadata["example_id"],
            "record_sha256": _canonical_record_hash(record),
            "source_description": metadata.get("source", ""),
            "author_or_origin": metadata.get("author", ""),
            "declared_permission_basis": metadata.get("permission_basis", ""),
            "rights_state": "owner_authorized_internal_training",
            "evidence": [{
                "evidence_id": evidence_id,
                "evidence_type": "recorded_project_owner_authorization",
                "description": "Existing per-record authorization metadata in the native dataset; internal training only.",
                "source_reference": metadata["example_id"],
            }],
            "permitted_scopes": ["internal_training"],
            "review": {
                "reviewer_name": "project_owner",
                "reviewer_role": "project owner",
                "reviewer_relationship": "project_owner",
                "reviewed_at_utc": reviewed_at,
                "decision": "approve",
                "rationale": rationale,
                "evidence_references_reviewed": [evidence_id],
            },
            "restrictions_or_notes": "Internal training only. No public dataset redistribution or model-weights distribution authorization is asserted.",
        })
    return {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "dataset_path": str(dataset_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "notice": "Generated only from explicit existing per-record project-owner authorization metadata. This records internal-training scope only; it does not grant redistribution or model-weights distribution rights.",
        "records": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = build_authorized_registry(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded internal-training authorization for {len(registry['records'])} original seed records: {args.output}")


if __name__ == "__main__":
    main()
