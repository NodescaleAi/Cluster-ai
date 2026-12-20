"""Validate and deterministically split approved conversation JSONL by record.

The split is record-level (not message-level), so turns from one conversation
cannot leak between train and validation. Input must pass the strict admission
validator first.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from validate_conversation_dataset import validate_record


def split_records(source: Path, validation_fraction: float = 0.1, seed: int = 42, stratify_language: bool = False):
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation fraction must be between 0.05 and 0.5")
    records = []
    seen = set()
    for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
        if metadata.get("evaluation_only") is True or metadata.get("split") in {"evaluation", "heldout", "test"}:
            raise ValueError(f"line {line_number}: evaluation-only record cannot enter SFT training or validation")
        errors, digest = validate_record(record, require_approved=True)
        if errors:
            raise ValueError(f"line {line_number}: " + "; ".join(errors))
        if digest in seen:
            raise ValueError(f"line {line_number}: duplicate conversation")
        seen.add(digest)
        records.append(record)
    if len(records) < 2:
        raise ValueError("at least two approved unique conversations are required")
    rng = random.Random(seed)
    if stratify_language:
        groups = {}
        for index, record in enumerate(records):
            language = record.get("metadata", {}).get("language", "unknown")
            groups.setdefault(language, []).append(index)
        validation_indices = set()
        for language in sorted(groups):
            indices = groups[language][:]
            rng.shuffle(indices)
            if len(indices) < 2:
                continue
            count = max(1, min(len(indices) - 1, round(len(indices) * validation_fraction)))
            validation_indices.update(indices[:count])
        if not validation_indices:
            indices = list(range(len(records)))
            rng.shuffle(indices)
            validation_indices.add(indices[0])
    else:
        indices = list(range(len(records)))
        rng.shuffle(indices)
        validation_count = max(1, min(len(records) - 1, round(len(records) * validation_fraction)))
        validation_indices = set(indices[:validation_count])
    train = [record for i, record in enumerate(records) if i not in validation_indices]
    validation = [record for i, record in enumerate(records) if i in validation_indices]
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/sft")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-language", action="store_true",
                        help="Keep language representation in both splits where a language has at least two records")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")
    try:
        train, validation = split_records(source, args.validation_fraction, args.seed, args.stratify_language)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("train.jsonl", train), ("validation.jsonl", validation)):
        (output / name).write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "validation_fraction_requested": args.validation_fraction,
        "train_records": len(train),
        "validation_records": len(validation),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "split_unit": "whole_conversation_record",
        "note": "Metadata is preserved. This split does not independently verify rights or content quality."
    }
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Train conversations: {len(train)} | validation conversations: {len(validation)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
