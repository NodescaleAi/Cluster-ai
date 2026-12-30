"""Explicitly invoked assistant tools for web search, page reading, and Python."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from cluster_ai.research import deep_search
from cluster_ai.research_pages import fetch_page_text

MAX_PYTHON_CODE = 8000
MAX_PYTHON_OUTPUT = 12000
PYTHON_TIMEOUT_SECONDS = 5


def search_web(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Search the public web and return source metadata plus readable page text."""
    return deep_search(query, max_results=max_results)


def read_webpage(url: str) -> dict[str, str]:
    """Read text from a public HTTP(S) webpage using the project's URL safety checks."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must be an absolute http:// or https:// address.")
    text = fetch_page_text(url, max_chars=12000)
    if not text:
        raise RuntimeError("The page could not be read (blocked, unsupported, or unavailable).")
    return {"url": url, "domain": parsed.hostname, "text": text}


def run_python(code: str, timeout: int = PYTHON_TIMEOUT_SECONDS) -> dict[str, str | int]:
    """Run user-requested Python in a separate process with a time/output limit.

    This is process isolation for reliability, NOT a security sandbox. Code runs
    with the current user's OS permissions. Only execute code the local user trusts.
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Python code cannot be empty.")
    if len(code) > MAX_PYTHON_CODE:
        raise ValueError(f"Python code exceeds the {MAX_PYTHON_CODE}-character limit.")
    if not 1 <= timeout <= 10:
        raise ValueError("timeout must be between 1 and 10 seconds.")

    with tempfile.TemporaryDirectory(prefix="clusterai-python-") as workdir:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-c", code],
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                check=False,
                env={"PATH": str(Path(sys.executable).parent), "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "")
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            return {"returncode": 124, "stdout": output[:MAX_PYTHON_OUTPUT],
                    "stderr": f"Execution timed out after {timeout} seconds."}

    return {
        "returncode": result.returncode,
        "stdout": result.stdout[:MAX_PYTHON_OUTPUT],
        "stderr": result.stderr[:MAX_PYTHON_OUTPUT],
    }
