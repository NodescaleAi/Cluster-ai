import unittest

from cluster_ai.tool_runtime import run_python, read_webpage


class ToolRuntimeTests(unittest.TestCase):
    def test_run_python_returns_stdout_and_exit_code(self):
        result = run_python("print(6 * 7)")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["stdout"].strip(), "42")

    def test_run_python_reports_syntax_errors(self):
        result = run_python("if:")
        self.assertNotEqual(result["returncode"], 0)
        self.assertTrue(result["stderr"])

    def test_run_python_rejects_empty_or_oversized_code(self):
        with self.assertRaises(ValueError):
            run_python("   ")
        with self.assertRaises(ValueError):
            run_python("x = 1\\n" * 5000)

    def test_run_python_enforces_timeout(self):
        result = run_python("while True: pass", timeout=1)
        self.assertEqual(result["returncode"], 124)
        self.assertIn("timed out", result["stderr"].lower())

    def test_read_webpage_rejects_non_http_url(self):
        with self.assertRaises(ValueError):
            read_webpage("file:///etc/passwd")


if __name__ == "__main__":
    unittest.main()
