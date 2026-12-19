"""Build a mixed multilingual corpus from one authorized UTF-8 text file per language.

Name files with language tags, for example en.txt, hi.txt, ur.txt, ar.txt.
Paragraphs are interleaved so one large language file does not simply appear
as a single uninterrupted block. This is data preparation, not translation.
"""
import argparse
from pathlib import Path


def load_paragraphs(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return [part.strip() for part in normalized.split("\n\n") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing one <language-tag>.txt file per language")
    parser.add_argument("--output", default="data/train.txt")
    parser.add_argument("--min-bytes-per-language", type=int, default=1)
    args = parser.parse_args()

    source_dir = Path(args.input_dir)
    destination = Path(args.output)
    if not source_dir.is_dir():
        parser.error(f"Input directory does not exist: {source_dir}")
    if args.min_bytes_per_language < 1:
        parser.error("--min-bytes-per-language must be positive")

    files = sorted(source_dir.glob("*.txt"))
    if not files:
        parser.error("No .txt language files found")

    languages = []
    for path in files:
        paragraphs = load_paragraphs(path)
        byte_count = len("\n\n".join(paragraphs).encode("utf-8"))
        if byte_count < args.min_bytes_per_language:
            parser.error(
                f"{path.name} has {byte_count} usable UTF-8 bytes; "
                f"need at least {args.min_bytes_per_language}"
            )
        languages.append((path.stem, paragraphs))

    # Round-robin by paragraph to mix languages throughout the corpus.
    output_parts = []
    max_paragraphs = max(len(paragraphs) for _, paragraphs in languages)
    for index in range(max_paragraphs):
        for language, paragraphs in languages:
            if index < len(paragraphs):
                output_parts.append(f"### Language: {language}\n{paragraphs[index]}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(output_parts) + "\n", encoding="utf-8")
    total_bytes = destination.stat().st_size
    print(f"Languages: {len(languages)}")
    print(f"Paragraphs: {len(output_parts)}")
    print(f"Prepared UTF-8 bytes: {total_bytes:,}")
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
