"""Create and validate an auditable, fail-closed rights evidence registry.

This tool records evidence and review metadata; it does not authenticate evidence
or provide a legal opinion. Registry edits must be reviewed by a responsible person.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
OWNER_ALIASES = {"project-owner", "project_owner", "owner"}
AI_REVIEWER_MARKERS = ("ai", "assistant", "bot", "model", "automated")


def _canonical_record_hash(record: dict) -> str:
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset(path: Path) -> tuple[str, list[dict]]:
    records = []
    dataset_ids = set()
    seen = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        metadata = record.get("metadata") if isinstance(record, dict) else None
        if not isinstance(metadata, dict):
            raise ValueError(f"line {line_no}: record metadata must be an object")
        example_id = metadata.get("example_id")
        dataset_id = metadata.get("dataset_id")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError(f"line {line_no}: metadata.example_id is required")
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError(f"line {line_no}: metadata.dataset_id is required")
        if example_id in seen:
            raise ValueError(f"line {line_no}: duplicate example_id {example_id}")
        seen.add(example_id)
        dataset_ids.add(dataset_id)
        records.append(record)
    if len(dataset_ids) != 1:
        raise ValueError("Dataset must contain records from exactly one dataset_id.")
    return next(iter(dataset_ids)), records


def _default_rights_state(metadata: dict) -> str:
    license_text = str(metadata.get("license", "")).casefold()
    if ("project-owner authorization" in license_text or "owner authorization" in license_text or "owner-declared" in license_text):
        return "owner_declared"
    return "evidence_pending"


def build_registry(dataset_path: Path) -> dict:
    dataset_id, records = load_dataset(dataset_path)
    entries = []
    for record in records:
        metadata = record["metadata"]
        entries.append({
            "example_id": metadata["example_id"],
            "record_sha256": _canonical_record_hash(record),
            "source_description": metadata.get("source", ""),
            "author_or_origin": metadata.get("author", ""),
            "declared_permission_basis": metadata.get("permission_basis", ""),
            "rights_state": _default_rights_state(metadata),
            "evidence": [],
            "permitted_scopes": [],
            "review": {
                "reviewer_name": "",
                "reviewer_role": "",
                "reviewer_relationship": "",
                "reviewed_at_utc": "",
                "decision": "pending",
                "rationale": "",
                "evidence_references_reviewed": [],
            },
            "restrictions_or_notes": "",
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "dataset_path": str(dataset_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "notice": (
            "Evidence registry only. Presence of a reference is not proof of authenticity, "
            "ownership, permission, reviewer qualification, or legal clearance."
        ),
        "records": entries,
    }


def _valid_utc(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _independent_review_valid(entry: dict, expected_scope: str) -> bool:
    review = entry.get("review")
    if not isinstance(review, dict) or review.get("decision") != "approve":
        return False
    name = review.get("reviewer_name")
    relationship = review.get("reviewer_relationship")
    role = review.get("reviewer_role")
    rationale = review.get("rationale")
    refs = review.get("evidence_references_reviewed")
    if not all(isinstance(x, str) and x.strip() for x in (name, relationship, role, rationale)):
        return False
    reviewer_key = name.casefold().replace(" ", "").replace("-", "_")
    if reviewer_key in {x.replace("-", "_") for x in OWNER_ALIASES}:
        return False
    if any(marker in (name + " " + role).casefold() for marker in AI_REVIEWER_MARKERS):
        return False
    if relationship.casefold() in {"project_owner", "owner", "author", "contributor", "self"}:
        return False
    if not _valid_utc(review.get("reviewed_at_utc")):
        return False
    if not isinstance(refs, list) or not refs or not all(isinstance(x, str) and x.strip() for x in refs):
        return False
    scopes = entry.get("permitted_scopes")
    if not isinstance(scopes, list) or expected_scope not in scopes:
        return False
    evidence = entry.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return False
    evidence_ids = {
        item.get("evidence_id") for item in evidence
        if isinstance(item, dict) and isinstance(item.get("evidence_id"), str)
    }
    return bool(evidence_ids.intersection(refs))


def _owner_internal_authorization_valid(entry: dict, record: dict, expected_scope: str) -> bool:
    """Accept recorded owner authorization for original project seeds, internal training only."""
    if expected_scope != "internal_training":
        return False
    metadata = record.get("metadata", {})
    source = metadata.get("source", "")
    license_text = str(metadata.get("license", "")).casefold()
    if not source.startswith("Original seed conversation authored specifically for the Cluster AI project"):
        return False
    if metadata.get("author") != "Cluster AI project seed content":
        return False
    if "project-owner authorization" not in license_text or "internal cluster ai training only" not in license_text:
        return False
    if entry.get("rights_state") != "owner_authorized_internal_training":
        return False
    if "internal_training" not in entry.get("permitted_scopes", []):
        return False
    review = entry.get("review", {})
    if not isinstance(review, dict) or review.get("decision") != "approve":
        return False
    reviewer = str(review.get("reviewer_name", "")).casefold().replace("-", "_").replace(" ", "")
    if reviewer not in {"project_owner", "owner"}:
        return False
    if review.get("reviewer_relationship") not in {"project_owner", "owner"}:
        return False
    if not isinstance(review.get("reviewer_role"), str) or "owner" not in review["reviewer_role"].casefold():
        return False
    if not _valid_utc(review.get("reviewed_at_utc")) or not isinstance(review.get("rationale"), str) or not review["rationale"].strip():
        return False
    evidence, refs = entry.get("evidence"), review.get("evidence_references_reviewed")
    if not isinstance(evidence, list) or not evidence or not isinstance(refs, list) or not refs:
        return False
    evidence_ids = {item.get("evidence_id") for item in evidence if isinstance(item, dict)}
    return bool(evidence_ids.intersection(refs))


def audit_registry(dataset_path: Path, registry_path: Path, required_scope: str | None = None) -> dict:
    dataset_id, records = load_dataset(dataset_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or registry.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported rights registry schema_version.")
    if registry.get("dataset_id") != dataset_id:
        raise ValueError("Registry dataset_id does not match the dataset.")
    entries = registry.get("records")
    if not isinstance(entries, list):
        raise ValueError("Registry records must be a list.")
    by_id = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("example_id"), str):
            raise ValueError("Every registry entry must contain example_id.")
        if entry["example_id"] in by_id:
            raise ValueError(f"Duplicate registry entry: {entry['example_id']}")
        by_id[entry["example_id"]] = entry
    dataset_by_id = {r["metadata"]["example_id"]: r for r in records}
    if set(by_id) != set(dataset_by_id):
        raise ValueError("Registry record IDs do not exactly match dataset record IDs.")

    blockers = []
    states = {}
    for example_id, record in dataset_by_id.items():
        entry = by_id[example_id]
        expected_hash = _canonical_record_hash(record)
        if entry.get("record_sha256") != expected_hash:
            blockers.append(f"{example_id}: record_hash_mismatch")
        state = entry.get("rights_state")
        state_key = state if isinstance(state, str) else "missing"
        states[state_key] = states.get(state_key, 0) + 1
        if required_scope:
            expected_state = (
                "cleared_internal_training" if required_scope == "internal_training"
                else "cleared_public_distribution"
            )
            owner_authorized = _owner_internal_authorization_valid(entry, record, required_scope)
            if state != expected_state and not owner_authorized:
                blockers.append(f"{example_id}: rights_state_not_{expected_state}")
            if not _independent_review_valid(entry, required_scope) and not owner_authorized:
                blockers.append(f"{example_id}: independent_evidence_review_incomplete_for_{required_scope}")

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "total_records": len(records),
        "rights_state_counts": states,
        "required_scope": required_scope,
        "passed": not blockers,
        "blockers": blockers,
        "note": (
            "A passing structural audit checks consistency and required fields only. "
            "Original project-owner seed content may use recorded owner authorization for internal training only. "
            "This does not authenticate evidence, verify a person's identity or qualifications, or decide legal rights."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create a blank evidence registry for every dataset record")
    init.add_argument("--dataset", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit", help="Check registry consistency and optional release scope")
    audit.add_argument("--dataset", type=Path, required=True)
    audit.add_argument("--registry", type=Path, required=True)
    audit.add_argument("--require-scope", choices=("internal_training", "public_dataset_distribution", "model_weights_distribution", "public_distribution"))
    args = parser.parse_args()
    try:
        if args.command == "init":
            result = build_registry(args.dataset)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Created registry for {len(result['records'])} records: {args.output}")
        else:
            result = audit_registry(args.dataset, args.registry, args.require_scope)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.require_scope and not result["passed"]:
                raise SystemExit(1)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
