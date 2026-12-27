"""Create a human contribution worksheet for original Cluster AI examples.

This creates empty contribution slots, not model-training examples. Nothing is
approved by this tool; each completed contribution must pass human review.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

TOPICS = {
    "ai_fundamentals": "Explain a basic AI or machine-learning concept accurately.",
    "dataset_governance": "Explain consent, provenance, privacy, licensing, or data quality.",
    "training_evaluation": "Explain training, validation, evaluation, or common failure modes.",
    "language_tokenization": "Explain text encoding, tokenization, scripts, or multilingual limits.",
    "software_engineering": "Explain a practical programming or software-engineering concept.",
    "assistant_behavior": "Demonstrate helpful, honest, safe assistant behavior in a realistic scenario.",
}
LANGUAGE_TARGETS = (
    ("en", "Latin", "English"),
    ("hi", "Devanagari", "Hindi written in Devanagari"),
    ("hinglish", "Latin", "Natural Hinglish written in Latin script"),
)
FIELDS = (
    "slot_id", "language", "language_description", "writing_script", "topic",
    "authoring_prompt", "question", "answer", "contributor_id",
    "permission_basis", "rights_statement", "source_notes",
    "consent_evidence_type", "consent_evidence_reference", "consent_scope",
    "consent_recorded_at_utc", "review_status",
    "reviewer_notes",
)


def build_rows() -> list[dict[str, str]]:
    rows = []
    for lang, script, description in LANGUAGE_TARGETS:
        for topic, guidance in TOPICS.items():
            slot = f"{lang}-{topic}"
            rows.append({
                "slot_id": slot,
                "language": lang,
                "language_description": description,
                "writing_script": script,
                "topic": topic,
                "authoring_prompt": (
                    f"{guidance} Write one original, self-contained question and "
                    f"a correct, clear answer in {description}. Avoid copied text, "
                    "private information, unsupported claims, and personal secrets. "
                    "Use your own words and include a brief example only if useful."
                ),
                "question": "",
                "answer": "",
                "contributor_id": "",
                "permission_basis": "",
                "rights_statement": "",
                "source_notes": "",
                "consent_evidence_type": "",
                "consent_evidence_reference": "",
                "consent_scope": "",
                "consent_recorded_at_utc": "",
                "review_status": "pending_human_review",
                "reviewer_notes": "",
            })
    return rows


def write_pack(output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/native_contribution_pack.csv"))
    args = parser.parse_args()
    count = write_pack(args.output)
    print(f"Wrote {count} empty contribution slots to {args.output}")
    print("All slots remain pending human review; this file is not training data.")


if __name__ == "__main__":
    main()
