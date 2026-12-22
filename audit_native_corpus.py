"""Audit exact and near-duplicate conversations across native dataset files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

DEFAULT_INPUTS = (
    "data/native/cluster_native_v1.jsonl",
    "data/native/cluster_native_v2_candidates.jsonl",
    "data/native/cluster_native_v3_dialogue_candidates.jsonl",
    "data/native/cluster_native_v4_dialogue_candidates.jsonl",
)


def normalized_text(record: dict) -> str:
    parts = []
    for message in record.get("messages", []):
        if isinstance(message, dict):
            parts.append(f"{str(message.get('role', '')).casefold()}: {str(message.get('content', '')).casefold()}")
    return " ".join(re.findall(r"[^\W_]+", " ".join(parts), flags=re.UNICODE))


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    words = text.split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def audit_corpus(paths: list[Path], near_duplicate_threshold: float = 0.90) -> dict:
    if not 0.0 < near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in (0, 1].")
    records, errors, seen_ids = [], [], {}
    exact = defaultdict(list)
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
            if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
                errors.append(f"{path}:{line_no}: record metadata must be an object")
                continue
            example_id = record["metadata"].get("example_id")
            if not isinstance(example_id, str) or not example_id.strip():
                errors.append(f"{path}:{line_no}: missing example_id")
                example_id = f"{path}:{line_no}"
            elif example_id in seen_ids:
                errors.append(f"duplicate example_id {example_id!r}: {seen_ids[example_id]} and {path}:{line_no}")
            else:
                seen_ids[example_id] = f"{path}:{line_no}"
            normalized = normalized_text(record)
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            exact[digest].append({"example_id": example_id, "path": str(path), "line": line_no})
            records.append({
                "example_id": example_id, "path": str(path), "line": line_no,
                "normalized": normalized, "shingles": shingles(normalized),
            })

    exact_groups = [group for group in exact.values() if len(group) > 1]
    for group in exact_groups:
        errors.append("exact normalized duplicate conversations: " + ", ".join(
            f"{item['example_id']} ({item['path']}:{item['line']})" for item in group
        ))

    near_pairs = []
    for index, left in enumerate(records):
        for right in records[index + 1:]:
            if left["normalized"] == right["normalized"]:
                continue
            a, b = left["shingles"], right["shingles"]
            if a and b:
                score = jaccard(a, b)
                if score >= near_duplicate_threshold:
                    near_pairs.append({
                        "left": {"example_id": left["example_id"], "path": left["path"], "line": left["line"]},
                        "right": {"example_id": right["example_id"], "path": right["path"], "line": right["line"]},
                        "shingle_jaccard": round(score, 4),
                        "requires_human_review": True,
                    })

    return {
        "schema_version": 1,
        "dataset_files": [str(path) for path in paths],
        "total_records": len(records),
        "unique_example_ids": len(seen_ids),
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_threshold": near_duplicate_threshold,
        "errors": errors,
        "passed": bool(records) and not errors,
        "limitations": [
            "Near-duplicate detection is lexical and may miss paraphrases or flag legitimate shared terminology.",
            "Near-duplicate pairs are review candidates, not automatic rejection decisions.",
            "This audit does not establish factuality, privacy, safety, language quality, consent, or legal rights.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, default=[Path(p) for p in DEFAULT_INPUTS])
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_corpus_quality_audit.json"))
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.90)
    args = parser.parse_args()
    try:
        report = audit_corpus(args.inputs, args.near_duplicate_threshold)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
