import pytest

from cluster_ai.tool_runtime import run_python, read_webpage


def test_run_python_returns_stdout_and_exit_code():
    result = run_python("print(6 * 7)")
    assert result["returncode"] == 0
    assert result["stdout"].strip() == "42"


def test_run_python_reports_syntax_errors():
    result = run_python("if:")
    assert result["returncode"] != 0
    assert result["stderr"]


def test_run_python_rejects_empty_or_oversized_code():
    with pytest.raises(ValueError):
        run_python("   ")
    with pytest.raises(ValueError):
        run_python("x = 1\n" * 5000)


def test_run_python_enforces_timeout():
    result = run_python("while True: pass", timeout=1)
    assert result["returncode"] == 124
    assert "timed out" in result["stderr"].lower()


def test_read_webpage_rejects_non_http_url():
    with pytest.raises(ValueError):
        read_webpage("file:///etc/passwd")
