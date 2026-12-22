"""Create deterministic, conversation-disjoint SFT splits after a full native rights audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from audit_native_dataset import audit_file


def prepare_splits(
    source: Path,
    train_path: Path,
    validation_path: Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.2,
) -> dict:
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("training and validation outputs must be different files")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be greater than 0 and less than 1")
    audit = audit_file(source)
    if not audit["passed"] or not audit["training_ready"]:
        raise ValueError(
            "Source dataset is not approved and rights-cleared for SFT: "
            + "; ".join(audit["errors"][:5])
        )

    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) < 2:
        raise ValueError("At least two approved conversations are required for SFT splitting")
    random.Random(seed).shuffle(records)
    validation_count = max(1, min(len(records) - 1, round(len(records) * validation_fraction)))
    validation_records = records[:validation_count]
    train_records = records[validation_count:]

    def write(path: Path, selected: list[dict]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in selected
        ).encode("utf-8")
        path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    train_hash = write(train_path, train_records)
    validation_hash = write(validation_path, validation_records)
    train_ids = {record["metadata"]["example_id"] for record in train_records}
    validation_ids = {record["metadata"]["example_id"] for record in validation_records}
    if train_ids & validation_ids:
        raise RuntimeError("SFT split contains overlapping example IDs")

    return {
        "schema_version": 1,
        "dataset_id": audit["dataset_id"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "train_example_ids": sorted(train_ids),
        "validation_example_ids": sorted(validation_ids),
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "rights_audit_passed": True,
        "training_ready": True,
        "note": "Conversation-level split; source readiness is based on declared human-review metadata, not independent legal verification.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/sft_split_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input dataset does not exist: {args.input}")
    try:
        report = prepare_splits(
            args.input, args.train_output, args.validation_output,
            seed=args.seed, validation_fraction=args.validation_fraction,
        )
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
