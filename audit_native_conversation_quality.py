"""Non-approving quality diagnostics for native conversation candidate datasets.

This report flags review priorities. It never approves content or rights and never
changes dataset records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SUPPORTED_LANGUAGES = {"en", "hi", "hinglish"}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def inspect_record(record: object, *, min_assistant_chars: int = 24,
                   max_message_chars: int = 4000) -> dict:
    if not isinstance(record, dict):
        return {"example_id": None, "language": "unknown", "flags": ["record_not_object"]}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    example_id = metadata.get("example_id")
    language = metadata.get("language", "unknown")
    messages = record.get("messages")
    flags = []
    if language not in SUPPORTED_LANGUAGES:
        flags.append("missing_or_unsupported_language_label")
    if not isinstance(messages, list):
        messages = []
        flags.append("messages_not_list")
    user_count = assistant_count = 0
    assistant_chars = 0
    assistant_texts = []
    message_lengths = []
    for message in messages:
        if not isinstance(message, dict):
            flags.append("message_not_object")
            continue
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str):
            flags.append("message_content_not_string")
            continue
        length = len(content.strip())
        message_lengths.append(length)
        if length > max_message_chars:
            flags.append("message_over_length_review_threshold")
        if role == "user":
            user_count += 1
        elif role == "assistant":
            assistant_count += 1
            assistant_chars += length
            assistant_texts.append(content)
            if length < min_assistant_chars:
                flags.append("short_assistant_turn")
        elif role != "system":
            flags.append("unsupported_role")
    if user_count == 0:
        flags.append("no_user_turn")
    if assistant_count == 0:
        flags.append("no_assistant_turn")
    if assistant_count and user_count and assistant_count > user_count:
        flags.append("assistant_turn_count_exceeds_user_turn_count")
    if assistant_texts:
        unique = len({normalize(text) for text in assistant_texts})
        if unique < len(assistant_texts):
            flags.append("repeated_assistant_turn_within_conversation")
    normalized = normalize(" ".join(assistant_texts))
    return {
        "example_id": example_id if isinstance(example_id, str) else None,
        "language": language if isinstance(language, str) else "unknown",
        "message_count": len(messages),
        "user_turns": user_count,
        "assistant_turns": assistant_count,
        "assistant_characters": assistant_chars,
        "assistant_unique_turns": len({normalize(text) for text in assistant_texts}),
        "assistant_text_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "flags": sorted(set(flags)),
    }


def audit_quality(paths: list[Path], *, min_assistant_chars: int = 24,
                  max_message_chars: int = 4000) -> dict:
    if min_assistant_chars < 1 or max_message_chars < min_assistant_chars:
        raise ValueError("length thresholds must be positive and max_message_chars >= min_assistant_chars")
    reports = []
    errors = []
    seen_ids = {}
    global_answers = {}
    for path in paths:
        if not path.is_file():
            errors.append(f"input file does not exist: {path}")
            continue
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_no}: invalid JSON: {exc.msg}")
                continue
            item = inspect_record(record, min_assistant_chars=min_assistant_chars,
                                  max_message_chars=max_message_chars)
            item["source"] = str(path)
            item["line"] = line_no
            if item["example_id"]:
                if item["example_id"] in seen_ids:
                    item["flags"].append("duplicate_example_id_across_inputs")
                    errors.append(f"duplicate example_id {item['example_id']!r}: {seen_ids[item['example_id']]} and {path}:{line_no}")
                else:
                    seen_ids[item["example_id"]] = f"{path}:{line_no}"
            answer_hash = item["assistant_text_sha256"]
            if item["assistant_turns"] == 1 and item["assistant_characters"] >= min_assistant_chars:
                if answer_hash in global_answers:
                    item["flags"].append("reused_single_turn_answer_candidate")
                else:
                    global_answers[answer_hash] = f"{path}:{line_no}"
            reports.append(item)

    language_counts = Counter(item["language"] for item in reports)
    flag_counts = Counter(flag for item in reports for flag in item["flags"])
    return {
        "schema_version": 1,
        "purpose": "non_approving_content_quality_triage",
        "inputs": [str(path) for path in paths],
        "records_inspected": len(reports),
        "unique_example_ids": len(seen_ids),
        "language_counts": dict(sorted(language_counts.items())),
        "flag_counts": dict(sorted(flag_counts.items())),
        "flagged_records": sum(bool(item["flags"]) for item in reports),
        "errors": errors,
        "records": reports,
        "passed": bool(reports) and not errors,
        "limitations": [
            "Flags are review prompts, not automatic rejection or approval decisions.",
            "Length and repetition heuristics cannot judge factuality, helpfulness, safety, privacy, or language fluency.",
            "Language labels are read from metadata and are not independently detected.",
            "This audit does not verify consent, licensing, ownership, or training rights.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, default=[
        Path("data/native/cluster_native_v1.jsonl"),
        Path("data/native/cluster_native_v2_candidates.jsonl"),
        Path("data/native/cluster_native_v3_dialogue_candidates.jsonl"),
    ])
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_conversation_quality.json"))
    parser.add_argument("--min-assistant-chars", type=int, default=24)
    parser.add_argument("--max-message-chars", type=int, default=4000)
    args = parser.parse_args()
    try:
        report = audit_quality(args.inputs, min_assistant_chars=args.min_assistant_chars,
                               max_message_chars=args.max_message_chars)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "records_inspected", "unique_example_ids", "language_counts",
        "flag_counts", "flagged_records", "errors", "passed"
    )}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
