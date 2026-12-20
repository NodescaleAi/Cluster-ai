"""Audit a training-run manifest, its corpus, metrics, and checkpoint hashes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from cluster_ai.checkpointing import stable_json_sha256


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_training_run(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported training run manifest schema.")
    required = {
        "status", "completed_steps", "max_steps", "corpus_path", "corpus_sha256",
        "metrics_file", "training_config", "training_config_sha256", "model_config_sha256",
        "tokenizer_sha256", "files",
    }
    missing = sorted(required - manifest.keys())
    if missing:
        raise ValueError("Manifest is missing fields: " + ", ".join(missing))
    for value_key, hash_key in (
        ("training_config", "training_config_sha256"),
        ("model_config", "model_config_sha256"),
        ("tokenizer", "tokenizer_sha256"),
    ):
        if value_key in manifest and stable_json_sha256(manifest[value_key]) != manifest[hash_key]:
            raise ValueError(f"Manifest {hash_key} does not match {value_key}.")
    if manifest["status"] not in {"running", "completed"}:
        raise ValueError("Manifest status must be running or completed.")
    if not 0 <= int(manifest["completed_steps"]) <= int(manifest["max_steps"]):
        raise ValueError("Manifest completed_steps is outside the configured range.")

    corpus = Path(manifest["corpus_path"])
    if not corpus.is_absolute():
        corpus = Path.cwd() / corpus
    if not corpus.is_file() or sha256_file(corpus) != manifest["corpus_sha256"]:
        raise ValueError("Training corpus is missing or its SHA-256 does not match.")

    metrics_path = manifest_path.parent / manifest["metrics_file"]
    if not metrics_path.is_file():
        raise ValueError("Training metrics CSV is missing.")
    with metrics_path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        expected = {"step", "train_loss", "validation_loss", "learning_rate"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError("Training metrics CSV has an invalid header.")
        rows = list(reader)
    steps = [int(row["step"]) for row in rows]
    if any(step < 0 or step >= int(manifest["completed_steps"]) for step in steps):
        raise ValueError("Metrics contain a step outside the completed training range.")
    if steps != sorted(set(steps)):
        raise ValueError("Metrics steps must be strictly increasing.")

    verified_files = {}
    for label, details in manifest["files"].items():
        relative = Path(details["path"])
        path = relative if relative.is_absolute() else manifest_path.parent / relative
        if not path.is_file():
            raise ValueError(f"Manifest file is missing: {label}")
        actual = sha256_file(path)
        if actual != details["sha256"]:
            raise ValueError(f"Manifest file hash mismatch: {label}")
        verified_files[label] = actual

    if manifest["status"] == "completed":
        if int(manifest["completed_steps"]) != int(manifest["max_steps"]):
            raise ValueError("Completed run does not match max_steps.")
        if "final_checkpoint" not in verified_files or "best_checkpoint" not in verified_files:
            raise ValueError("Completed run must include verified best and final checkpoints.")

    return {
        "schema_version": 1,
        "status": manifest["status"],
        "completed_steps": manifest["completed_steps"],
        "max_steps": manifest["max_steps"],
        "metrics_rows": len(rows),
        "corpus_sha256": manifest["corpus_sha256"],
        "verified_files": verified_files,
        "integrity_check": "passed",
        "limitations": [
            "Hashes verify file identity, not dataset rights, review quality, or training correctness.",
            "A valid run manifest does not establish model response quality or multilingual competence.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/training_run_audit.json"))
    args = parser.parse_args()
    try:
        report = audit_training_run(args.manifest)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
