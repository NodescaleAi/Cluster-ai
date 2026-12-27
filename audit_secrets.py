"""Scan tracked text files for a small set of high-confidence secret formats."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

PATTERNS = {
    "aws_access_key_id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "private_key_header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
SKIP_PARTS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "artifacts", "node_modules"}
MAX_FILE_BYTES = 2 * 1024 * 1024


def scan(root: Path, allowlist_path: Path | None = None) -> list[dict]:
    root = root.resolve()
    allowlist = []
    if allowlist_path and allowlist_path.is_file():
        allowlist = json.loads(allowlist_path.read_text(encoding="utf-8")).get("entries", [])
    findings = []
    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        capture_output=True, check=False,
    )
    if tracked.returncode == 0:
        paths = [root / item.decode("utf-8") for item in tracked.stdout.split(b"\0") if item]
    else:
        # Temporary roots in focused tests need no Git metadata. Real repo runs
        # use tracked files only, keeping ignored/private local datasets unread.
        paths = list(root.rglob("*"))
    for path in sorted(paths):
        if not path.is_file() or any(part in SKIP_PARTS for part in path.relative_to(root).parts):
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = path.read_bytes()
            if b"\0" in raw:
                continue
            text = raw.decode("utf-8")
        except (OSError, UnicodeError):
            continue
        digest = hashlib.sha256(raw).hexdigest()
        for line_number, line in enumerate(text.splitlines(), 1):
            for rule, pattern in PATTERNS.items():
                if pattern.search(line):
                    relative = path.relative_to(root).as_posix()
                    suppressed = any(
                        item.get("path") == relative and item.get("sha256") == digest
                        and item.get("rule") == rule and isinstance(item.get("reason"), str)
                        and item["reason"].strip()
                        for item in allowlist if isinstance(item, dict)
                    )
                    if not suppressed:
                        findings.append({"path": relative, "line": line_number, "rule": rule})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--allowlist", type=Path, default=Path(".secret-scan-allowlist.json"))
    args = parser.parse_args()
    findings = scan(args.root, args.allowlist)
    print(json.dumps({"status": "failed" if findings else "passed", "findings": findings,
                      "limitations": ["Only listed high-confidence formats are detected.",
                                      "A clean scan does not prove the absence of secrets."]}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
