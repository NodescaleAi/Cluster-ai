"""Prepare a pretraining text corpus only from approved native conversations."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_native_dataset import audit_file
from cluster_ai.conversation import END_MARKER, ROLE_MARKERS

TRANSFORMATION_VERSION = "native-chat-serialization-v1"
TRANSFORMATION_SPEC = {
    "version": TRANSFORMATION_VERSION,
    "encoding": "utf-8",
    "roles": "cluster_ai.conversation.ROLE_MARKERS",
    "assistant_terminator": "cluster_ai.conversation.END_MARKER",
    "whitespace": "strip each message content; preserve internal whitespace",
}


def prepare(input_path: Path, output_path: Path, manifest_path: Path) -> dict:
    audit = audit_file(input_path)
    if not audit["passed"]:
        raise ValueError("Native dataset audit failed: " + "; ".join(audit["errors"][:5]))
    if not audit["training_ready"]:
        raise ValueError(
            f"Native dataset is not training-ready: {audit['pending_or_unapproved_records']} "
            "records are pending or unapproved. Human review is required."
        )

    pieces = []
    for line_number, raw in enumerate(input_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        metadata = record["metadata"]
        if metadata["dataset_id"] != audit["dataset_id"]:
            raise ValueError(f"line {line_number}: unexpected dataset id")
        for message in record["messages"]:
            role = message["role"]
            content = message["content"].strip()
            pieces.append(f"{ROLE_MARKERS[role]}\n{content}")
            if role == "assistant":
                pieces.append(END_MARKER)
        pieces.append("\n")

    text = "\n".join(pieces).strip() + "\n"
    encoded = text.encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(encoded)
    transformation_json = json.dumps(TRANSFORMATION_SPEC, sort_keys=True, separators=(",", ":"))
    manifest = {
        "schema_version": 1,
        "transformation_version": TRANSFORMATION_VERSION,
        "transformation_spec_sha256": hashlib.sha256(transformation_json.encode("utf-8")).hexdigest(),
        "dataset_id": audit["dataset_id"],
        "source_dataset": str(input_path),
        "source_dataset_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "corpus_path": str(output_path),
        "corpus_sha256": hashlib.sha256(encoded).hexdigest(),
        "corpus_utf8_bytes": len(encoded),
        "conversation_records": audit["total_records"],
        "language_counts": audit["language_counts"],
        "review_status_counts": audit["review_status_counts"],
        "training_ready": True,
        "preparation": "serialized approved native conversations; no third-party corpus",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/native/cluster_native_v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/native/native_pretrain.txt"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/native_corpus_manifest.json"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    try:
        manifest = prepare(args.input, args.output, args.manifest)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
