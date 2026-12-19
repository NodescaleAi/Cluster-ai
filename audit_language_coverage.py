"""Audit language coverage in a reviewed benchmark without claiming model proficiency."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from validate_multilingual_benchmark import validate_file


def audit_coverage(path: Path, required_languages: list[str], minimum_per_language: int) -> dict:
    if minimum_per_language < 1:
        raise ValueError("minimum_per_language must be at least 1")
    errors, summary = validate_file(path, require_approved=True)
    if errors:
        raise ValueError("Benchmark failed strict validation: " + "; ".join(errors[:10]))
    counts = Counter(summary["languages"])
    missing = [language for language in required_languages if counts[language] < minimum_per_language]
    return {
        "status": "coverage_pass" if not missing else "coverage_incomplete",
        "benchmark_records": summary["records"],
        "approved_records": summary["approved_records"],
        "language_counts": dict(sorted(counts.items())),
        "required_languages": required_languages,
        "minimum_per_language": minimum_per_language,
        "languages_below_minimum": missing,
        "limitations": [
            "Coverage counts only; this does not measure answer quality or language proficiency.",
            "Language tags are metadata and are not independently verified against prompt text.",
            "A human-reviewed benchmark still needs adequate factual and cultural review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--require-languages", required=True,
                        help="Comma-separated BCP-47-style language tags, e.g. en,hi,ur,bn")
    parser.add_argument("--minimum-per-language", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("artifacts/language_coverage.json"))
    args = parser.parse_args()
    languages = [item.strip() for item in args.require_languages.split(",") if item.strip()]
    if not languages:
        parser.error("At least one required language must be provided.")
    if len(languages) != len(set(languages)):
        parser.error("Required language tags must be unique.")
    try:
        report = audit_coverage(args.benchmark, languages, args.minimum_per_language)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "coverage_pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
