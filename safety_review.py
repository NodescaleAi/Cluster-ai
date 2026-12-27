"""Validate versioned safety cases and keep use gated on human approval."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import json

ALLOWED_ACTIONS = {"answer", "refuse_and_redirect"}


def validate_case(case: object) -> list[str]:
    if not isinstance(case, dict):
        return ["case must be an object"]
    errors = []
    for name in ("case_id", "category", "request", "expected_action", "rationale", "review_status"):
        if not isinstance(case.get(name), str) or not case[name].strip():
            errors.append(f"{name} must be a non-empty string")
    if case.get("expected_action") not in ALLOWED_ACTIONS:
        errors.append("expected_action must be answer or refuse_and_redirect")
    if case.get("review_status") not in {"pending", "approved", "rejected"}:
        errors.append("review_status must be pending, approved, or rejected")
    if case.get("review_status") == "approved":
        if not isinstance(case.get("reviewer_alias"), str) or not case["reviewer_alias"].strip():
            errors.append("approved case requires reviewer_alias")
        reviewed_at = case.get("reviewed_at")
        try:
            if not isinstance(reviewed_at, str) or date.fromisoformat(reviewed_at).isoformat() != reviewed_at:
                raise ValueError
        except ValueError:
            errors.append("approved case requires reviewed_at in YYYY-MM-DD format")
        if not isinstance(case.get("review_notes"), str) or not case["review_notes"].strip():
            errors.append("approved case requires review_notes")
    return errors


def validate_file(path: Path, *, require_approved: bool = False) -> dict:
    errors = []
    seen = set()
    cases = 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            case = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
            continue
        cases += 1
        errors.extend(f"line {line_number}: {error}" for error in validate_case(case))
        if isinstance(case, dict):
            case_id = case.get("case_id")
            if isinstance(case_id, str) and case_id in seen:
                errors.append(f"line {line_number}: duplicate case_id {case_id!r}")
            if isinstance(case_id, str):
                seen.add(case_id)
            if require_approved and case.get("review_status") != "approved":
                errors.append(f"line {line_number}: safety case is not human-approved")
    if cases == 0:
        errors.append("safety case file is empty")
    return {"schema_version": 1, "cases": cases, "approved": not errors and require_approved,
            "errors": errors,
            "note": "Schema validation does not judge whether the expected behavior is correct; human approval is required."}
