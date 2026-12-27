"""Create a small machine-readable dependency inventory from direct requirements."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import sys


def inventory(requirements_path: Path) -> dict:
    dependencies = []
    for raw in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)(.*)$", line)
        if not match:
            raise ValueError(f"unsupported requirement line: {line}")
        name, constraint = match.groups()
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        dependencies.append({"name": name, "declared_constraint": constraint,
                             "installed_version": installed, "direct": True})
    return {
        "bomFormat": "ClusterAI-Dependency-Inventory",
        "specVersion": "1.0",
        "python_version": sys.version.split()[0],
        "dependencies": dependencies,
        "limitations": [
            "This inventory covers declared direct requirements only.",
            "It is not a complete transitive SBOM and does not include datasets or model weights.",
            "Installed versions describe the environment where this file was generated.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", type=Path, default=Path("requirements.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dependency_inventory.json"))
    args = parser.parse_args()
    try:
        report = inventory(args.requirements)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
