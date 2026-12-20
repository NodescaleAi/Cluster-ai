"""Checkpoint integrity helpers for safe, atomic model persistence."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_SCHEMA_VERSION = 1


def stable_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_metadata(model_config: dict, tokenizer_config: dict) -> dict:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config_sha256": stable_json_sha256(model_config),
        "tokenizer_sha256": stable_json_sha256(tokenizer_config),
    }


def validate_checkpoint_payload(checkpoint: dict) -> dict:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary.")
    required = {"model_state_dict", "model_config", "tokenizer", "parameter_count"}
    missing = sorted(required - checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(missing)}")

    metadata = checkpoint.get("checkpoint_metadata")
    if metadata is not None:
        if not isinstance(metadata, dict) or metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint metadata schema.")
        expected = checkpoint_metadata(checkpoint["model_config"], checkpoint["tokenizer"])
        for key in ("model_config_sha256", "tokenizer_sha256"):
            if metadata.get(key) != expected[key]:
                raise ValueError(f"Checkpoint {key} does not match its payload.")

    return checkpoint


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    return validate_checkpoint_payload(checkpoint)


def atomic_torch_save(payload: dict, destination: str | Path, *, overwrite: bool = False) -> Path:
    """Write a checkpoint atomically; never replace an existing file unless opted in."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Checkpoint already exists: {path}. Pass --overwrite-checkpoints to replace it.")

    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        with temporary_path.open("rb") as saved:
            os.fsync(saved.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            # Hard-link creation is atomic and fails if the destination already exists.
            os.link(temporary_path, path)
            temporary_path.unlink()
    finally:
        temporary_path.unlink(missing_ok=True)
    return path
