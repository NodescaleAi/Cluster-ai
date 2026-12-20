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
    required_fields = (
        "TERMUX_PKG_HOMEPAGE",
        "TERMUX_PKG_DESCRIPTION",
        "TERMUX_PKG_LICENSE",
        "TERMUX_PKG_MAINTAINER",
        "TERMUX_PKG_VERSION",
        "TERMUX_PKG_SRCURL",
        "TERMUX_PKG_GIT_COMMIT",
        "TERMUX_PKG_GIT_COMMIT_DATE",
        "TERMUX_PKG_DEPENDS",
    )
    for field in required_fields:
        if not re.search(rf"^{field}=", recipe, re.MULTILINE):
            errors.append(f"missing package field: {field}")

    source = re.search(r"^TERMUX_PKG_SRCURL=(.+)$", recipe, re.MULTILINE)
    if not source or source.group(1) != "git+https://github.com/NodescaleAi/Cluster-ai.git":
        errors.append("package source must use the canonical Git repository URL")

    commit = re.search(r"^TERMUX_PKG_GIT_COMMIT=([0-9a-f]{40})$", recipe, re.MULTILINE)
    if not commit:
        errors.append("package source must pin a full 40-character Git commit")
    commit_date = re.search(
        r"^TERMUX_PKG_GIT_COMMIT_DATE=(\d{4}\.\d{2}\.\d{2})$",
        recipe,
        re.MULTILINE,
    )
    if not commit_date:
        errors.append("pinned Git source must declare its expected commit date")

    dependencies = re.search(r'^TERMUX_PKG_DEPENDS="([^"]+)"$', recipe, re.MULTILINE)
    if not dependencies or "python-torch" not in dependencies.group(1).split(", "):
        errors.append("package must declare the Termux python-torch runtime dependency")

    if "refs/heads/main" in recipe:
        errors.append("package source must not use a moving branch URL")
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
    print("Git source is pinned; Termux validates the requested commit during source checkout.")
    print("This does not prove a .deb can be built or PyTorch can run on-device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
