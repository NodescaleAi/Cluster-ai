"""Audit UTF-8 byte-tokenizer round-trip and declared language coverage.

This measures text encoding/decoding integrity only. It does not measure model
understanding, translation quality, fluency, factuality, or language proficiency.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cluster_ai.tokenizer import ByteTokenizer

SUPPORTED_LABELS = {"en", "hi", "hinglish"}


def audit(path: Path) -> dict[str, Any]:
    tokenizer = ByteTokenizer()
    language_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    issues: list[dict[str, Any]] = []
    total = 0
    total_chars = 0
    total_utf8_bytes = 0
    exact_round_trips = 0

    with path.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            total += 1
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.append({"line": line_no, "issue": f"invalid JSON: {exc.msg}"})
                continue
            if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
                issues.append({"line": line_no, "issue": "record metadata must be an object"})
                continue
            metadata = record["metadata"]
            language = metadata.get("language")
            if not isinstance(language, str) or not language.strip():
                issues.append({"line": line_no, "issue": "missing language label"})
            else:
                language_counts[language] += 1
                if language not in SUPPORTED_LABELS:
                    issues.append({"line": line_no, "issue": f"unknown language label: {language}"})
            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                issues.append({"line": line_no, "issue": "messages must be a non-empty list"})
                continue
            record_ok = True
            for index, message in enumerate(messages):
                if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                    issues.append({"line": line_no, "issue": f"messages[{index}].content must be text"})
                    record_ok = False
                    continue
                content = message["content"]
                role_counts[str(message.get("role", "unknown"))] += 1
                encoded = tokenizer.encode(content)
                decoded = tokenizer.decode(encoded)
                total_chars += len(content)
                total_utf8_bytes += len(content.encode("utf-8"))
                if decoded != content:
                    issues.append({"line": line_no, "issue": f"UTF-8 round-trip mismatch in message {index}"})
                    record_ok = False
            if record_ok:
                exact_round_trips += 1

    return {
        "schema_version": 1,
        "input": str(path),
        "records": total,
        "records_with_exact_round_trip": exact_round_trips,
        "language_counts": dict(sorted(language_counts.items())),
        "message_role_counts": dict(sorted(role_counts.items())),
        "unicode_character_count": total_chars,
        "utf8_byte_count": total_utf8_bytes,
        "encoding_integrity_passed": total > 0 and not issues and exact_round_trips == total,
        "issues": issues,
        "limitations": [
            "UTF-8 byte round-trip proves encoding integrity only, not language understanding.",
            "Language labels are trusted declarations and are not independently classified.",
            "No model checkpoint is loaded and no generation quality is measured.",
            "Human evaluation by fluent reviewers is required for fluency, meaning, factuality, and safety."
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 JSONL file with metadata.language and messages")
    parser.add_argument("--output", type=Path, default=Path("artifacts/multilingual_encoding_audit.json"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    try:
        report = audit(args.input)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["encoding_integrity_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
