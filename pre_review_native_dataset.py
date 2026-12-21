"""Conservative pre-review triage; never approves or modifies dataset records."""
from __future__ import annotations
import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path
from typing import Any
from validate_conversation_dataset import validate_record

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")

def _digest(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def review_file(source: Path) -> dict[str, Any]:
    issues, seen, languages = [], {}, Counter()
    records_scanned = 0
    with source.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.append({"line": line_no, "example_id": None,
                    "findings": [f"Invalid JSON: {exc.msg}"], "triage": "needs_human_review"})
                continue
            records_scanned += 1
            metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
            example_id = metadata.get("example_id") if isinstance(metadata, dict) else None
            findings = []
            errors, _ = validate_record(record, require_approved=False)
            findings.extend(f"Structure: {error}" for error in errors)
            language = metadata.get("language") if isinstance(metadata, dict) else None
            if isinstance(language, str) and language:
                languages[language] += 1
            else:
                findings.append("Metadata: missing declared language label.")
            messages = record.get("messages") if isinstance(record, dict) else None
            digest = _digest(messages)
            if digest:
                if digest in seen:
                    findings.append(f"Duplicate: conversation content matches line {seen[digest]}.")
                else:
                    seen[digest] = line_no
            if isinstance(messages, list):
                for index, message in enumerate(messages):
                    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                        continue
                    content = message["content"]
                    if EMAIL_RE.search(content):
                        findings.append(f"Privacy: possible email address in message {index}.")
                    if PHONE_RE.search(content):
                        findings.append(f"Privacy: possible phone number in message {index}.")
                    if SECRET_RE.search(content):
                        findings.append(f"Security: possible API key or access token in message {index}.")
            if not findings:
                findings.append("No deterministic triage issue found; meaning, factuality, safety, language quality, and rights still require qualified review.")
            issues.append({"line": line_no, "example_id": example_id, "language": language,
                "findings": findings, "triage": "needs_human_review"})
    return {
        "schema_version": 1, "tool": "Cluster AI native dataset pre-review",
        "mode": "deterministic_triage_only", "source": source.name,
        "records_scanned": records_scanned, "language_counts": dict(sorted(languages.items())),
        "records_requiring_human_review": len(issues), "records_approved": 0,
        "source_modified": False, "issues": issues,
        "limitations": [
            "This tool is not Cluster AI model inference and does not understand conversation meaning.",
            "It cannot establish factual correctness, helpfulness, safety, language fluency, consent, or legal rights.",
            "Email and phone patterns may produce false positives and do not detect all personal information.",
            "A clean triage result is not approval; every record still requires human/project-owner review.",
            "No review_status, license, permission_basis, or source field is changed."
        ]
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_pre_review.json"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input dataset does not exist: {args.input}")
    try:
        report = review_file(args.input)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
