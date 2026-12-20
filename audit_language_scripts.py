"""Audit declared language tags against observed Unicode writing systems.

This is diagnostic only: script frequency cannot identify a language or prove fluency.
"""
import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def script_of(char: str) -> str:
    name = unicodedata.name(char, "")
    for marker, label in (
        ("LATIN", "Latin"), ("DEVANAGARI", "Devanagari"),
        ("ARABIC", "Arabic"), ("BENGALI", "Bengali"),
        ("GURMUKHI", "Gurmukhi"), ("TAMIL", "Tamil"),
        ("TELUGU", "Telugu"), ("THAI", "Thai"),
        ("CYRILLIC", "Cyrillic"), ("CJK", "CJK"),
        ("HIRAGANA", "Hiragana"), ("KATAKANA", "Katakana"),
        ("HANGUL", "Hangul"),
    ):
        if marker in name:
            return label
    return "Other"


def audit_file(path: Path) -> dict:
    counts = defaultdict(Counter)
    records_by_language = Counter()
    missing_language = []
    total = 0
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
            raise ValueError(f"line {line_no}: record metadata must be an object")
        language = record["metadata"].get("language")
        if not isinstance(language, str) or not language.strip():
            missing_language.append(line_no)
            language = "missing"
        records_by_language[language] += 1
        messages = record.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"line {line_no}: messages must be a list")
        record_scripts = Counter()
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                continue
            for char in message["content"]:
                if char.isalpha():
                    label = script_of(char)
                    counts[language][label] += 1
                    record_scripts[label] += 1
        example_id = record["metadata"].get("example_id", f"line-{line_no}")
        if language == "hi" and record_scripts["Latin"] > 0 and record_scripts["Devanagari"] == 0:
            warnings_for_record = f"hi example {example_id}: Latin-only text; review whether this is romanized Hindi."
            record_warnings.append(warnings_for_record)
        total += 1
    if not total:
        raise ValueError("dataset contains no records")

    languages = {}
    warnings = []
    for language in sorted(records_by_language):
        script_counts = counts[language]
        letters = sum(script_counts.values())
        dominant = script_counts.most_common(1)[0][0] if letters else "none"
        languages[language] = {
            "records": records_by_language[language],
            "letter_counts_by_script": dict(sorted(script_counts.items())),
            "dominant_script": dominant,
            "letters_counted": letters,
        }
        if language == "hi" and script_counts["Devanagari"] == 0:
            warnings.append("hi: no Devanagari letters detected; review whether examples are romanized Hindi.")
        if language == "hinglish" and script_counts["Latin"] == 0:
            warnings.append("hinglish: no Latin letters detected; review the language/script annotation.")
        if language == "en" and script_counts["Latin"] == 0:
            warnings.append("en: no Latin letters detected; review the language/script annotation.")
    if missing_language:
        warnings.append(f"{len(missing_language)} record(s) have no language tag.")
    return {
        "schema_version": 1,
        "total_records": total,
        "languages": languages,
        "records_missing_language_tag": missing_language,
        "warnings": warnings,
        "limitations": [
            "Unicode script counts are not language identification.",
            "Romanized Hindi can be valid Hindi; this report only flags it for annotation review.",
            "Mixed-language text and transliteration require human review.",
            "Counts do not measure fluency, factual accuracy, translation quality, or model proficiency.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 conversation JSONL")
    parser.add_argument("--output", type=Path, default=Path("artifacts/language_script_audit.json"))
    args = parser.parse_args()
    try:
        report = audit_file(args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
