import json
import tempfile
import unittest
from pathlib import Path

from audit_native_conversation_quality import audit_quality, inspect_record


def record(example_id="x", language="en", messages=None):
    return {
        "metadata": {"example_id": example_id, "language": language},
        "messages": messages or [
            {"role": "user", "content": "Explain a useful concept."},
            {"role": "assistant", "content": "Here is a clear explanation with a practical example."},
        ],
    }


class NativeConversationQualityTests(unittest.TestCase):
    def test_clean_record_has_no_flags(self):
        result = inspect_record(record())
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["assistant_turns"], 1)

    def test_short_assistant_turn_is_flagged_not_rejected(self):
        result = inspect_record(record(messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]))
        self.assertIn("short_assistant_turn", result["flags"])

    def test_missing_language_label_is_flagged(self):
        self.assertIn("missing_or_unsupported_language_label",
                      inspect_record(record(language="unknown"))["flags"])

    def test_repeated_assistant_turn_is_flagged(self):
        result = inspect_record(record(messages=[
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "A sufficiently long repeated answer."},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "A sufficiently long repeated answer."},
        ]))
        self.assertIn("repeated_assistant_turn_within_conversation", result["flags"])

    def test_cross_file_reused_answer_is_flagged_without_failing_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "a.jsonl"
            b = root / "b.jsonl"
            answer = "A sufficiently long answer reused across records."
            a.write_text(json.dumps(record("a", messages=[
                {"role": "user", "content": "Question one"},
                {"role": "assistant", "content": answer},
            ])) + "\n", encoding="utf-8")
            b.write_text(json.dumps(record("b", messages=[
                {"role": "user", "content": "Question two"},
                {"role": "assistant", "content": answer},
            ])) + "\n", encoding="utf-8")
            report = audit_quality([a, b])
            self.assertTrue(report["passed"])
            self.assertIn("reused_single_turn_answer_candidate", report["records"][1]["flags"])

    def test_duplicate_ids_fail_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "same.jsonl"
            row = json.dumps(record("same"))
            path.write_text(row + "\n" + row + "\n", encoding="utf-8")
            report = audit_quality([path])
            self.assertFalse(report["passed"])
            self.assertTrue(any("duplicate example_id" in error for error in report["errors"]))

    def test_missing_file_fails_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            report = audit_quality([Path(directory) / "missing.jsonl"])
            self.assertFalse(report["passed"])

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            audit_quality([], min_assistant_chars=0)


if __name__ == "__main__":
    unittest.main()
