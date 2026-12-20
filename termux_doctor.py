"""Read-only diagnostics for the Cluster AI Termux installation."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


def check_torch() -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.__version__)"],
            check=False, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"could not run Python import check: {exc}"
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return False, detail[-1] if detail else "PyTorch import failed"
    return True, f"PyTorch {result.stdout.strip()}"


def build_report(app_dir: Path, checkpoint: Path) -> tuple[list[str], bool]:
    lines = [
        f"Platform: {platform.system()} {platform.machine()}",
        f"Python: {sys.version.split()[0]}",
        f"App directory: {app_dir}",
    ]
    ready = True
    required = [
        app_dir / "chat.py",
        app_dir / "cluster_ai" / "model.py",
        app_dir / "cluster_ai" / "tokenizer.py",
    ]
    for path in required:
        ok = path.is_file()
        lines.append(f"{'OK' if ok else 'MISSING'} app file: {path.name}")
        ready = ready and ok

    torch_ok, torch_detail = check_torch()
    lines.append(f"{'OK' if torch_ok else 'BLOCKED'} PyTorch: {torch_detail}")
    ready = ready and torch_ok

    checkpoint_ok = checkpoint.is_file()
    lines.append(
        f"{'OK' if checkpoint_ok else 'MISSING'} checkpoint: {checkpoint}"
    )
    ready = ready and checkpoint_ok
    if platform.system() != "Linux" or "aarch64" not in platform.machine().lower():
        lines.append("WARNING: this installation is not running on Android/Linux ARM64.")
    if not ready:
        lines.append("Status: NOT READY — fix the blocked or missing items above.")
    else:
        lines.append("Status: READY for a local inference smoke test (quality not assessed).")
    return lines, ready


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ.get(
            "CLUSTERAI_CHECKPOINT",
            str(Path.home() / ".clusterai" / "cluster_ai.pt"),
        )),
    )
    args = parser.parse_args()
    lines, ready = build_report(args.app_dir, args.checkpoint)
    print("\n".join(lines))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
