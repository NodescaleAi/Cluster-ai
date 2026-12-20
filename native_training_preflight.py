"""Check whether the native-only training pipeline is ready to launch.

This is a read-only preflight: it never approves data, prepares a corpus, or trains.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_native_dataset import audit_file


def run_preflight(dataset_path: Path, config_path: Path) -> dict:
    blockers: list[str] = []
    warnings: list[str] = []

    if not dataset_path.is_file():
        return {
            "status": "blocked",
            "training_ready": False,
            "dataset": str(dataset_path),
            "config": str(config_path),
            "blockers": [f"Native dataset does not exist: {dataset_path}"],
            "warnings": [],
            "actions": ["Create or locate the original native dataset, then rerun this preflight."],
        }
    if not config_path.is_file():
        return {
            "status": "blocked",
            "training_ready": False,
            "dataset": str(dataset_path),
            "config": str(config_path),
            "blockers": [f"Training config does not exist: {config_path}"],
            "warnings": [],
            "actions": ["Restore the native CPU training config, then rerun this preflight."],
        }

    audit = audit_file(dataset_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if not audit["passed"]:
        blockers.extend(audit["errors"])
    if not audit["training_ready"]:
        blockers.append(
            f"{audit['pending_or_unapproved_records']} of {audit['total_records']} "
            "records are pending or unapproved; complete human review first."
        )
    if config.get("dataset_id") != audit["dataset_id"]:
        blockers.append("Training config dataset_id does not match the audited native dataset.")
    if not isinstance(config.get("max_steps"), int) or config["max_steps"] < 1:
        blockers.append("Training config max_steps must be a positive integer.")
    if not isinstance(config.get("data_path"), str) or not config["data_path"].strip():
        blockers.append("Training config data_path must be a non-empty path.")
    if not isinstance(config.get("data_manifest_path"), str) or not config["data_manifest_path"].strip():
        blockers.append("Training config data_manifest_path must be a non-empty path.")

    if audit["total_records"] < 1000:
        warnings.append(
            "The native dataset is very small for language-model training; a successful run "
            "will be an engineering smoke experiment, not evidence of assistant capability."
        )
    if audit["language_counts"].get("hi", 0) and audit["language_counts"].get("hinglish", 0):
        warnings.append(
            "Hindi and Hinglish records exist, but their count and writing-system coverage "
            "must not be interpreted as multilingual competence."
        )

    ready = not blockers
    actions = []
    if ready:
        actions.extend([
            "Prepare the native-only corpus and SHA-256 manifest.",
            "Run the configured fresh-initialization training command.",
            "Review train/validation loss and generated outputs; do not infer quality from loss alone.",
        ])
    else:
        actions.extend([
            "Export the native review sheet with review_native_dataset.py export.",
            "Review every example for correctness, privacy, safety, language, topic tags, and rights.",
            "Apply decisions to a new reviewed JSONL file; do not edit approval flags without review.",
            "Rerun this preflight after all records are approved and rights are established.",
        ])

    return {
        "schema_version": 1,
        "status": "ready_for_corpus_preparation" if ready else "blocked",
        "training_ready": ready,
        "dataset": str(dataset_path),
        "dataset_id": audit["dataset_id"],
        "total_records": audit["total_records"],
        "approved_records": audit["approved_records"],
        "pending_or_unapproved_records": audit["pending_or_unapproved_records"],
        "language_counts": audit["language_counts"],
        "config": str(config_path),
        "configured_max_steps": config.get("max_steps"),
        "blockers": blockers,
        "warnings": warnings,
        "actions": actions,
        "note": (
            "This read-only preflight checks structure, declared provenance, review states, "
            "and config consistency. It cannot verify that human declarations are truthful "
            "or independently establish legal rights."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/native_cpu.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/native_training_preflight.json"))
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    try:
        report = run_preflight(args.dataset, args.config)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_ready and not report["training_ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
