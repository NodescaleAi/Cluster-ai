"""Validate and normalize a plain-text corpus for Cluster AI."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source UTF-8 .txt file")
    parser.add_argument("--output", default="data/train.txt")
    parser.add_argument("--min-bytes", type=int, default=1024)
    args = parser.parse_args()

    source = Path(args.input)
    destination = Path(args.output)
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")
    if args.min_bytes < 1:
        parser.error("--min-bytes must be positive.")

    text = source.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    lines = [line.strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    if not cleaned:
        parser.error("The input contains no usable text after cleanup.")

    encoded_size = len(cleaned.encode("utf-8"))
    if encoded_size < args.min_bytes:
        parser.error(
            f"Corpus has {encoded_size} UTF-8 bytes; at least {args.min_bytes} required."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(cleaned + "\n", encoding="utf-8")
    print(f"Prepared corpus: {destination}")
    print(f"UTF-8 bytes: {encoded_size:,}")
    print(f"Characters: {len(cleaned):,}")
    print(f"Lines: {len(cleaned.splitlines()):,}")


if __name__ == "__main__":
    main()
