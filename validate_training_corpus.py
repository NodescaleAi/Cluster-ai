"""Validate that every requested language has usable text before pretraining.

This checks file presence, UTF-8 readability, paragraph count, and byte minimums.
It does not prove language identity, factual quality, or licensing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect_language(path: Path, min_bytes: int) -> dict:
    text = path.read_text(encoding="utf-8")
    paragraphs = [part.strip() for part in text.replace("\r\n", "\n").replace("\r", "\n").split("\n\n") if part.strip()]
    byte_count = len(text.encode("utf-8"))
    return {
        "language": path.stem,
        "file": path.name,
        "utf8_bytes": byte_count,
        "paragraphs": len(paragraphs),
        "valid": bool(paragraphs) and byte_count >= min_bytes,
    }


def validate(input_dir: Path, required: list[str], min_bytes: int) -> dict:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    found = {path.stem: path for path in input_dir.glob("*.txt")}
    missing = [language for language in required if language not in found]
    results = [inspect_language(found[language], min_bytes) for language in required if language in found]
    invalid = [item["language"] for item in results if not item["valid"]]
    return {
        "required_languages": required,
        "missing_languages": missing,
        "invalid_languages": invalid,
        "languages": results,
        "valid": not missing and not invalid,
        "minimum_bytes_per_language": min_bytes,
        "limitations": [
            "Filename tags are trusted; language identity is not automatically detected.",
            "Byte count and paragraph count do not measure text quality.",
            "This validator does not verify source licenses or attribution.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--required-languages", required=True, help="Comma-separated ISO 639-3 language tags")
    parser.add_argument("--min-bytes-per-language", type=int, default=1000)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if args.min_bytes_per_language < 1:
        parser.error("--min-bytes-per-language must be positive")
    required = sorted({item.strip().lower() for item in args.required_languages.split(",") if item.strip()})
    if not required:
        parser.error("At least one required language must be specified")

    try:
        report = validate(args.input_dir, required, args.min_bytes_per_language)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not report["valid"]:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
