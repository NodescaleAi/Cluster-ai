"""Checkpoint integrity helpers for safe, atomic model persistence."""
from __future__ import annotations

import ctypes
import hashlib
import platform
import sys
import json
import os
import pickle
import random
import tempfile
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_SCHEMA_VERSION = 1
RESUME_SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_save(payload: dict, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with temporary_path.open("rb") as saved:
            os.fsync(saved.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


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


def validate_resume_payload(payload: dict, *, model_config: dict, tokenizer_config: dict,
                            training_config: dict, corpus_sha256: str) -> dict:
    if not isinstance(payload, dict) or payload.get("resume_schema_version") != RESUME_SCHEMA_VERSION:
        raise ValueError("Unsupported or invalid resume checkpoint schema.")
    expected = {
        "model_config_sha256": stable_json_sha256(model_config),
        "tokenizer_sha256": stable_json_sha256(tokenizer_config),
        "training_config_sha256": stable_json_sha256(training_config),
        "corpus_sha256": corpus_sha256,
    }
    metadata = payload.get("resume_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Resume checkpoint is missing resume metadata.")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Resume checkpoint {key} mismatch; refusing to mix incompatible runs.")
    required = {"model_state_dict", "optimizer_state_dict", "next_step", "rng_state"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Resume checkpoint is missing fields: {', '.join(missing)}")
    if type(payload["next_step"]) is not int or payload["next_step"] < 0:
        raise ValueError("Resume checkpoint next_step must be a non-negative integer.")
    return payload


def capture_rng_state() -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    if not isinstance(state, dict) or "python" not in state or "torch" not in state:
        raise ValueError("Resume checkpoint RNG state is incomplete.")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])



def resolve_checkpoint(directory: str | Path, selection: str = "final",
                      prefix: str = "cluster_ai") -> Path:
    """Resolve best/final/latest within an explicitly selected run directory."""
    if selection not in {"best", "final", "latest"}:
        raise ValueError("checkpoint selection must be best, final, or latest")
    if not isinstance(prefix, str) or not prefix or Path(prefix).name != prefix:
        raise ValueError("checkpoint prefix must be a simple filename stem")
    filename = f"{prefix}_best.pt" if selection == "best" else f"{prefix}.pt"
    path = Path(directory) / filename
    if not path.is_file():
        raise FileNotFoundError(f"Selected {selection} checkpoint does not exist: {path}")
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError("Checkpoint file could not be safely decoded.") from exc
    return validate_checkpoint_payload(checkpoint)


def _rename_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish source without replacing an existing destination."""
    if not (sys.platform.startswith("linux") or sys.platform == "android"):
        raise NotImplementedError("Atomic no-replace rename requires Linux or Android.")

    syscall_numbers = {
        "aarch64": 276,
        "arm64": 276,
        "x86_64": 316,
        "amd64": 316,
        "armv7l": 382,
        "i386": 353,
        "i686": 353,
    }
    machine = platform.machine().lower()
    syscall_number = syscall_numbers.get(machine)
    if syscall_number is None:
        raise NotImplementedError(
            f"renameat2 syscall number is unknown for {machine!r}."
        )

    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    result = syscall(
        ctypes.c_long(syscall_number),
        ctypes.c_int(-100),  # AT_FDCWD
        ctypes.c_char_p(os.fsencode(source)),
        ctypes.c_int(-100),  # AT_FDCWD
        ctypes.c_char_p(os.fsencode(destination)),
        ctypes.c_uint(1),  # RENAME_NOREPLACE
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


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
            _rename_noreplace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path
