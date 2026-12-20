"""Static safety checks for the draft Termux package metadata."""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECIPE = REPO / "packaging/termux-package/clusterai/build.sh"
WRAPPER = REPO / "packaging/termux/bin/clusterai"
DOCTOR = REPO / "termux_doctor.py"


def main() -> int:
    recipe = RECIPE.read_text(encoding="utf-8")
    wrapper = WRAPPER.read_text(encoding="utf-8")
    errors = []
    for field in ("TERMUX_PKG_HOMEPAGE", "TERMUX_PKG_DESCRIPTION",
                  "TERMUX_PKG_LICENSE", "TERMUX_PKG_MAINTAINER",
                  "TERMUX_PKG_VERSION", "TERMUX_PKG_SRCURL"):
        if not re.search(rf"^{field}=", recipe, re.MULTILINE):
            errors.append(f"missing package field: {field}")
    if "TERMUX_PKG_SHA256=SKIP" in recipe or "TERMUX_PKG_SHA256=SKIP_CHECKSUM" in recipe:
        errors.append("package recipe disables source checksum verification")
    if "refs/heads/main" in recipe:
        errors.append("package source must be pinned to an immutable release/tag")
    for path in (WRAPPER, DOCTOR):
        if not path.is_file():
            errors.append(f"missing runtime file: {path.relative_to(REPO)}")
    if "--doctor" not in wrapper or "termux_doctor.py" not in wrapper:
        errors.append("CLI wrapper must expose the read-only --doctor command")
    if errors:
        print("Termux package audit: BLOCKED")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Termux package audit: static checks passed.")
    print("This does not prove a .deb can be built or PyTorch can run on-device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
