"""Read and identify a dataset as one immutable, in-memory training snapshot."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class DatasetSnapshot:
    """Exact bytes captured once before a run starts, with their SHA-256 identity."""

    path: str
    content: bytes
    sha256: str

    @property
    def byte_count(self) -> int:
        return len(self.content)


def capture_dataset(path: str | Path, expected_sha256: str | None = None) -> DatasetSnapshot:
    """Capture a dataset file and optionally enforce a manifest hash.

    Training consumes ``content`` from this object after validation instead of
    reopening the path, so the bytes used by the run stay bound to the hash.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"Dataset snapshot source is not a regular file: {source}")
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Dataset snapshot hash mismatch for {source}.")
    return DatasetSnapshot(str(source.resolve()), content, digest)
