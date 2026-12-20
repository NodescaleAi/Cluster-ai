"""Losslessly annotate legacy native JSONL records with schema version 1."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from cluster_ai.dataset_schema import migrate_record


def migrate_file(source: Path, destination: Path) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("destination must differ from source; migration never overwrites input")
    rows = []
    for line_no, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            rows.append(migrate_record(json.loads(raw)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("source contains no records")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temp_name = handle.name
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    try:
        count = migrate_file(args.input, args.output)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Migrated {count} records to schema v1. Review status and rights were not changed.")


if __name__ == "__main__":
    main()
