"""Compare native JSONL snapshots without printing conversation text."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from validate_conversation_dataset import validate_record


def snapshot(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {line_no}: invalid JSON: {exc.msg}") from exc
        errors, digest = validate_record(record, require_approved=False)
        if errors or not digest:
            raise ValueError(f"{path}: line {line_no}: " + "; ".join(errors))
        example_id = record["metadata"].get("example_id")
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError(f"{path}: line {line_no}: metadata.example_id is required")
        if example_id in records:
            raise ValueError(f"{path}: duplicate example_id {example_id!r}")
        records[example_id] = digest
    return records


def compare(before_path: Path, after_path: Path) -> dict:
    before, after = snapshot(before_path), snapshot(after_path)
    before_ids, after_ids = set(before), set(after)
    added = sorted(after_ids - before_ids)
    removed = sorted(before_ids - after_ids)
    changed = sorted(key for key in before_ids & after_ids if before[key] != after[key])
    return {
        "schema_version": 1,
        "before": {"file": before_path.name, "records": len(before),
                   "sha256": hashlib.sha256(before_path.read_bytes()).hexdigest()},
        "after": {"file": after_path.name, "records": len(after),
                  "sha256": hashlib.sha256(after_path.read_bytes()).hexdigest()},
        "added_ids": added, "removed_ids": removed, "changed_ids": changed,
        "unchanged_records": len(before_ids & after_ids) - len(changed),
        "limitations": ["Only IDs and conversation hashes are reported; text is not copied.",
                        "A diff does not establish rights, correctness, privacy, or review approval."]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_dataset_diff.json"))
    args = parser.parse_args()
    for path in (args.before, args.after):
        if not path.is_file():
            parser.error(f"input file not found: {path}")
    try:
        report = compare(args.before, args.after)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
