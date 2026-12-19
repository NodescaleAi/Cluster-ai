"""Create a bounded, balanced training slice from local language text files.

Reads one <language-tag>.txt file per language without loading entire source files.
The output is local training data and must not be committed to Git.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator


def paragraphs(path: Path) -> Iterator[str]:
    buffer: list[str] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            cleaned = line.strip()
            if cleaned:
                buffer.append(cleaned)
            elif buffer:
                yield " ".join(buffer)
                buffer.clear()
    if buffer:
        yield " ".join(buffer)


def collect_language(path: Path, limit: int) -> list[str]:
    selected: list[str] = []
    used = 0
    for paragraph in paragraphs(path):
        tagged = f"### Language: {path.stem}\n{paragraph}"
        size = len(tagged.encode("utf-8")) + 2
        if size > limit - used:
            continue
        selected.append(tagged)
        used += size
        if used >= limit:
            break
    if not selected:
        raise ValueError(f"No complete paragraph from {path.name} fits the {limit}-byte limit.")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", default="data/train.txt", type=Path)
    parser.add_argument("--max-bytes-per-language", type=int, default=524288)
    args = parser.parse_args()

    if args.max_bytes_per_language < 128:
        parser.error("--max-bytes-per-language must be at least 128")
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        parser.error("No language .txt files found")

    language_rows = [(path.stem, collect_language(path, args.max_bytes_per_language)) for path in files]
    rows: list[str] = []
    for index in range(max(len(items) for _, items in language_rows)):
        for _, items in language_rows:
            if index < len(items):
                rows.append(items[index])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(rows) + "\n", encoding="utf-8")
    print(f"Languages: {len(language_rows)}")
    print(f"Paragraphs: {len(rows)}")
    print(f"Training corpus bytes: {args.output.stat().st_size:,}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
