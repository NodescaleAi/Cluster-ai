"""Audit multilingual text files before mixing them into a training corpus.

This checks file size, paragraph counts, very short paragraphs, and exact duplicates.
It does not identify languages, judge factual quality, or validate dataset licenses.
"""
import argparse
import json
from pathlib import Path


def split_paragraphs(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return [part.strip() for part in normalized.split("\n\n") if part.strip()]


def audit_directory(input_dir: Path, short_bytes: int = 20) -> dict:
    files = sorted(input_dir.glob("*.txt"))
    if not files:
        raise ValueError(f"No .txt language files found in {input_dir}")

    entries = []
    seen: set[str] = set()
    duplicate_total = 0
    for path in files:
        paragraphs = split_paragraphs(path.read_text(encoding="utf-8"))
        byte_count = sum(len(p.encode("utf-8")) for p in paragraphs)
        short_count = sum(len(p.encode("utf-8")) < short_bytes for p in paragraphs)
        duplicates = 0
        for paragraph in paragraphs:
            if paragraph in seen:
                duplicates += 1
                duplicate_total += 1
            else:
                seen.add(paragraph)
        entries.append({
            "language": path.stem,
            "file": path.name,
            "paragraphs": len(paragraphs),
            "utf8_bytes": byte_count,
            "short_paragraphs": short_count,
            "duplicate_paragraphs": duplicates,
            "empty": not paragraphs,
        })

    sizes = [item["utf8_bytes"] for item in entries if item["utf8_bytes"] > 0]
    ratio = (max(sizes) / min(sizes)) if sizes else None
    warnings = []
    for item in entries:
        if item["empty"]:
            warnings.append(f"{item['file']}: no usable paragraphs")
        if item["short_paragraphs"]:
            warnings.append(
                f"{item['file']}: {item['short_paragraphs']} paragraph(s) "
                f"under {short_bytes} UTF-8 bytes"
            )
        if item["duplicate_paragraphs"]:
            warnings.append(
                f"{item['file']}: {item['duplicate_paragraphs']} exact duplicate(s) "
                "already seen in this scan"
            )
    if ratio is not None and ratio > 2:
        warnings.append(f"Language corpus size ratio is {ratio:.2f}:1 (largest/smallest); review balance")

    return {
        "languages": entries,
        "language_count": len(entries),
        "total_paragraphs": sum(item["paragraphs"] for item in entries),
        "total_utf8_bytes": sum(item["utf8_bytes"] for item in entries),
        "duplicate_paragraphs": duplicate_total,
        "size_ratio_largest_to_smallest": round(ratio, 3) if ratio is not None else None,
        "warnings": warnings,
        "limitations": [
            "File names are treated as language tags; language identity is not detected.",
            "Byte counts are not token counts or measures of language quality.",
            "Exact duplicate detection is literal and does not detect near-duplicates.",
            "Licenses, privacy, factual accuracy, and translation quality require human review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory with one UTF-8 <language-tag>.txt file per language")
    parser.add_argument("--output", help="Optional path for a JSON audit report")
    parser.add_argument("--short-bytes", type=int, default=20, help="Flag paragraphs shorter than this many UTF-8 bytes")
    parser.add_argument("--fail-on-warnings", action="store_true", help="Exit with status 1 when warnings are found")
    args = parser.parse_args()
    if args.short_bytes < 0:
        parser.error("--short-bytes cannot be negative")

    try:
        report = audit_directory(Path(args.input_dir), args.short_bytes)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Languages: {report['language_count']}")
    print(f"Paragraphs: {report['total_paragraphs']:,}")
    print(f"UTF-8 bytes: {report['total_utf8_bytes']:,}")
    print(f"Exact duplicates: {report['duplicate_paragraphs']:,}")
    print("Per-language breakdown:")
    for item in report["languages"]:
        print(
            f"  {item['language']}: {item['paragraphs']} paragraphs, "
            f"{item['utf8_bytes']:,} bytes, {item['short_paragraphs']} short, "
            f"{item['duplicate_paragraphs']} duplicate"
        )
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")

    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {destination}")
    if args.fail_on_warnings and report["warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
