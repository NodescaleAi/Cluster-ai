"""Audit teacher-generated candidate conversations without granting approval."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from validate_conversation_dataset import validate_record

DOMAINS = {"everyday_conversation", "general_knowledge", "writing_and_explanations", "mathematics", "logic_and_reasoning", "programming", "debugging", "multilingual_dialogue"}
LANGUAGES = {"en", "hi", "hinglish"}

def audit_candidates(path: Path) -> dict:
    seen_ids, seen_hashes = set(), set()
    domains, languages = Counter(), Counter()
    errors, total = [], 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        total += 1
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append({"line": line_number, "errors": [f"invalid JSON: {exc.msg}"]})
            continue
        issues, digest = validate_record(record, require_approved=False)
        metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
        example_id = metadata.get("example_id")
        tags = metadata.get("topic_tags")
        language = metadata.get("language")
        if not isinstance(example_id, str) or not example_id.strip() or example_id in seen_ids:
            issues.append("missing or duplicate metadata.example_id")
        else:
            seen_ids.add(example_id)
        if not isinstance(tags, list) or len(tags) != 1 or tags[0] not in DOMAINS:
            issues.append("metadata.topic_tags must contain exactly one supported domain")
        else:
            domains[tags[0]] += 1
        if language not in LANGUAGES:
            issues.append("metadata.language is unsupported")
        else:
            languages[language] += 1
        if metadata.get("review_status") != "pending_human_review":
            issues.append("teacher candidates must remain pending_human_review")
        if not isinstance(metadata.get("license"), str) or "pending" not in metadata["license"].casefold():
            issues.append("teacher candidate must retain an unresolved rights-review marker")
        if digest and digest in seen_hashes:
            issues.append("duplicate conversation content")
        if digest:
            seen_hashes.add(digest)
        if issues:
            errors.append({"line": line_number, "errors": issues})
    return {
        "schema_version": 1,
        "total_records": total,
        "domain_counts": dict(sorted(domains.items())),
        "language_counts": dict(sorted(languages.items())),
        "missing_domains": sorted(DOMAINS - domains.keys()),
        "missing_languages": sorted(LANGUAGES - languages.keys()),
        "passed": total > 0 and not errors,
        "training_eligible": False,
        "human_review_required": True,
        "rights_review_required": True,
        "errors": errors,
        "note": "This audit checks structure and coverage only. It does not establish answer quality, factuality, safety, ownership, or training rights.",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/teacher_candidate_audit.json"))
    args = parser.parse_args()
    try:
        report = audit_candidates(args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
