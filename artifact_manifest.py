"""Create and verify SHA-256 manifests for published run/CI artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def create_manifest(root: Path, paths: list[Path]) -> dict:
    root = root.resolve()
    entries = []
    for supplied in paths:
        path = supplied if supplied.is_absolute() else root / supplied
        resolved = path.resolve()
        if root not in resolved.parents or not resolved.is_file():
            raise ValueError(f"artifact must be a file inside root: {supplied}")
        data = resolved.read_bytes()
        entries.append({"path": resolved.relative_to(root).as_posix(), "size_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    if not entries:
        raise ValueError("at least one artifact is required")
    return {"schema_version": 1, "files": sorted(entries, key=lambda item: item["path"])}


def verify_manifest(root: Path, manifest: dict) -> list[str]:
    root = root.resolve()
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("unsupported artifact manifest")
    errors = []
    seen = set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            errors.append("invalid file entry")
            continue
        path = (root / entry["path"]).resolve()
        if root not in path.parents:
            errors.append(f"path escapes artifact root: {entry['path']}")
            continue
        if entry["path"] in seen:
            errors.append(f"duplicate manifest path: {entry['path']}")
            continue
        seen.add(entry["path"])
        if not path.is_file():
            errors.append(f"missing artifact: {entry['path']}")
            continue
        data = path.read_bytes()
        if len(data) != entry.get("size_bytes") or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            errors.append(f"artifact integrity mismatch: {entry['path']}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--root", type=Path, default=Path("."))
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("paths", nargs="+")
    verify = sub.add_parser("verify")
    verify.add_argument("--root", type=Path, default=Path("."))
    verify.add_argument("manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "create":
            result = create_manifest(args.root, [Path(path) for path in args.paths])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return 0
        errors = verify_manifest(args.root, json.loads(args.manifest.read_text(encoding="utf-8")))
        print(json.dumps({"passed": not errors, "errors": errors}, indent=2))
        return 1 if errors else 0
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
