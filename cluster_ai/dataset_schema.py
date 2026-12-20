"""Versioned native conversation-record schema and safe legacy migration.

Schema v1 adds an explicit integer schema_version at the record root. The
migration is lossless: it only annotates records that have no version. Unknown
versions are rejected rather than guessed or silently rewritten.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

CURRENT_SCHEMA_VERSION = 1


def validate_schema(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return ["record must be an object"]
    version = record.get("schema_version")
    if type(version) is not int:
        return ["schema_version must be an integer"]
    if version != CURRENT_SCHEMA_VERSION:
        return [f"unsupported schema_version {version}; supported version is {CURRENT_SCHEMA_VERSION}"]
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return ["metadata must be an object"]
    if not isinstance(record.get("messages"), list):
        return ["messages must be a list"]
    return []


def migrate_record(record: Any) -> dict:
    """Return a copied v1 record; never mutate input or downgrade a newer schema."""
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    migrated = deepcopy(record)
    version = migrated.get("schema_version")
    if version is None:
        migrated["schema_version"] = CURRENT_SCHEMA_VERSION
    elif type(version) is not int or version != CURRENT_SCHEMA_VERSION:
        raise ValueError(f"cannot migrate unsupported schema_version {version!r}")
    errors = validate_schema(migrated)
    if errors:
        raise ValueError("; ".join(errors))
    return migrated
