"""Validate that AI preliminary screening never substitutes for human review or rights clearance."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_NOTE = "This is not independent fact-checking, human approval, or rights clearance."


def audit_file(path: Path) -> dict:
    errors: list[str] = []
    counts = {"records": 0, "preliminary_pass": 0, "human_content_pending": 0,
              "human_content_approved": 0, "rights_pending": 0}
    seen: set[str] = set()

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        counts["records"] += 1
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc.msg}")
            continue
        metadata = record.get("metadata") if isinstance(record, dict) else None
        if not isinstance(metadata, dict):
            errors.append(f"line {line_no}: metadata must be an object")
            continue

        example_id = metadata.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            errors.append(f"line {line_no}: missing example_id")
        elif example_id in seen:
            errors.append(f"line {line_no}: duplicate example_id {example_id}")
        else:
            seen.add(example_id)

        review = metadata.get("ai_preliminary_review")
        if not isinstance(review, dict):
            errors.append(f"line {line_no}: missing ai_preliminary_review")
            continue
        if review.get("status") != "preliminary_pass":
            errors.append(f"line {line_no}: unexpected preliminary status")
        else:
            counts["preliminary_pass"] += 1
        if review.get("reviewer") != "AI editorial screening":
            errors.append(f"line {line_no}: unexpected preliminary reviewer")
        if REQUIRED_NOTE not in str(review.get("note", "")):
            errors.append(f"line {line_no}: required limitation disclaimer missing")
        scope = review.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append(f"line {line_no}: screening scope missing")
        timestamp = review.get("reviewed_at_utc")
        try:
            parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"line {line_no}: reviewed_at_utc must be ISO-8601 UTC")

        # Rights must remain independently pending; AI screening cannot clear them.
        if review.get("rights_clearance") != "pending":
            errors.append(f"line {line_no}: AI screening must not clear rights")
        else:
            counts["rights_pending"] += 1

        content_review = metadata.get("content_review")
        content_is_approved = isinstance(content_review, dict) and (
            content_review.get("status") == "approved"
            and content_review.get("scope") == "content_only"
            and content_review.get("decision") == "approve"
        )
        expected_human = "approved" if content_is_approved else "pending"
        actual_human = review.get("human_content_approval")
        if actual_human != expected_human:
            errors.append(
                f"line {line_no}: human_content_approval must be {expected_human!r} "
                "based on the separate content_review record"
            )
        if actual_human == "pending":
            counts["human_content_pending"] += 1
        elif actual_human == "approved":
            counts["human_content_approved"] += 1

    return {
        "passed": not errors,
        "training_authorized": False,
        "counts": counts,
        "errors": errors,
        "limitations": (
            "This audit checks metadata consistency only. It does not fact-check content, "
            "verify human decisions, establish legal rights, or authorize training."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    report = audit_file(args.input)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
