"""Structured, append-only training run events without dataset contents."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

EVENT_SCHEMA_VERSION = 1


def classify_failure(error: BaseException) -> str:
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return "input_or_configuration"
    if isinstance(error, FileNotFoundError):
        return "missing_artifact"
    if isinstance(error, OSError):
        return "filesystem_or_resource"
    if isinstance(error, RuntimeError):
        return "runtime_or_model"
    return "unknown"


class RunEventLogger:
    def __init__(self, path: str | Path, run_id: str | None = None):
        self.path = Path(path)
        self.run_id = run_id or str(uuid.uuid4())

    def emit(self, event: str, *, step: int | None = None, details: dict | None = None) -> dict:
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event must be a non-empty string")
        if step is not None and (type(step) is not int or step < 0):
            raise ValueError("step must be a non-negative integer or None")
        if details is not None and not isinstance(details, dict):
            raise ValueError("details must be an object or None")
        payload = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "step": step,
            "details": details or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
        return payload
