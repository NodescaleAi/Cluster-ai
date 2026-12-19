"""Build a mixed multilingual corpus from authorized UTF-8 text files.

Each input file is named <language-tag>.txt. Paragraphs are interleaved.
Optional deterministic balancing keeps the same paragraph count per language.
This is data preparation, not translation or language verification.
"""
import argparse
import json
from pathlib import Path


def load_paragraphs(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return [part.strip() for part in normalized.split("\n\n") if part.strip()]


def evenly_sample(paragraphs: list[str], count: int) -> list[str]:
    """Select count entries spread deterministically across the full source."""
    if count >= len(paragraphs):
        return list(paragraphs)
    if count <= 0:
        return []
    if count == 1:
        return [paragraphs[len(paragraphs) // 2]]
    last = len(paragraphs) - 1
    indices = [(i * last) // (count - 1) for i in range(count)]
    return [paragraphs[index] for index in indices]


def prepare(input_dir: Path, min_bytes_per_language: int = 1, balance_languages: bool = False):
    files = sorted(input_dir.glob("*.txt"))
    if not files:
        raise ValueError("No .txt language files found")

    languages = []
    for path in files:
        paragraphs = load_paragraphs(path)
        byte_count = len("\n\n".join(paragraphs).encode("utf-8"))
        if byte_count < min_bytes_per_language:
            raise ValueError(
                f"{path.name} has {byte_count} usable UTF-8 bytes; "
                f"need at least {min_bytes_per_language}"
            )
        if not paragraphs:
            raise ValueError(f"{path.name} contains no usable paragraphs")
        languages.append((path.stem, paragraphs))

    target_count = min(len(paragraphs) for _, paragraphs in languages) if balance_languages else None
    selected = []
    for language, paragraphs in languages:
        chosen = evenly_sample(paragraphs, target_count) if target_count is not None else paragraphs
        selected.append((language, chosen))

    output_parts = []
    max_paragraphs = max(len(paragraphs) for _, paragraphs in selected)
    for index in range(max_paragraphs):
        for language, paragraphs in selected:
            if index < len(paragraphs):
                output_parts.append(f"### Language: {language}\n{paragraphs[index]}")

    report = {
        "languages": {
            language: {
                "source_paragraphs": len(dict(languages)[language]),
                "selected_paragraphs": len(paragraphs),
                "selected_utf8_bytes": len("\n\n".join(paragraphs).encode("utf-8")),
            }
            for language, paragraphs in selected
        },
        "balanced_by_paragraph_count": balance_languages,
        "target_paragraphs_per_language": target_count,
        "output_paragraphs": len(output_parts),
    }
    return "\n\n".join(output_parts) + "\n", report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing one <language-tag>.txt file per language")
    parser.add_argument("--output", default="data/train.txt")
    parser.add_argument("--min-bytes-per-language", type=int, default=1)
    parser.add_argument("--balance-languages", action="store_true", help="Select an equal paragraph count per language, spread across each source")
    parser.add_argument("--report", help="Optional JSON report path")
    args = parser.parse_args()

    source_dir = Path(args.input_dir)
    destination = Path(args.output)
    if not source_dir.is_dir():
        parser.error(f"Input directory does not exist: {source_dir}")
    if args.min_bytes_per_language < 1:
        parser.error("--min-bytes-per-language must be positive")
    try:
        corpus, report = prepare(source_dir, args.min_bytes_per_language, args.balance_languages)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(corpus, encoding="utf-8")
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Languages: {len(report['languages'])}")
    print(f"Paragraphs: {report['output_paragraphs']}")
    print(f"Balanced by paragraph count: {args.balance_languages}")
    print(f"Prepared UTF-8 bytes: {destination.stat().st_size:,}")
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
