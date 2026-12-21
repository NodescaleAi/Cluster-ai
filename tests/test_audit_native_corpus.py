import json
import tempfile
import unittest
from pathlib import Path

from audit_native_corpus import audit_corpus


def record(example_id, user, assistant):
    return {
        "metadata": {"example_id": example_id},
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


class NativeCorpusAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_detects_exact_duplicate_across_dataset_files(self):
        left = self.write("v1.jsonl", [record("v1-1", "What is a unit test?", "A unit test checks a small unit of code.")])
        right = self.write("v2.jsonl", [record("v2-1", " WHAT IS A UNIT TEST ", "A unit test checks a small unit of code!")])
        report = audit_corpus([left, right])
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["exact_duplicate_groups"]), 1)

    def test_flags_reused_example_ids_across_files(self):
        left = self.write("a.jsonl", [record("same-id", "Question alpha", "Answer alpha")])
        right = self.write("b.jsonl", [record("same-id", "Question beta", "Answer beta")])
        report = audit_corpus([left, right])
        self.assertFalse(report["passed"])
        self.assertTrue(any("duplicate example_id" in error for error in report["errors"]))

    def test_near_duplicate_is_reported_for_human_review_not_auto_rejected(self):
        left = self.write("a.jsonl", [record(
            "a1", "Explain unit tests in Python with a small example",
            "A unit test checks one small function in isolation and catches regressions."
        )])
        right = self.write("b.jsonl", [record(
            "b1", "Explain unit tests in Python with a small example please",
            "A unit test checks one small function in isolation and catches regressions."
        )])
        report = audit_corpus([left, right], near_duplicate_threshold=0.75)
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["near_duplicate_pairs"]), 1)
        self.assertTrue(report["near_duplicate_pairs"][0]["requires_human_review"])

    def test_missing_input_fails(self):
        report = audit_corpus([self.root / "missing.jsonl"])
        self.assertFalse(report["passed"])
        self.assertTrue(report["errors"])

    def test_rejects_invalid_threshold(self):
        path = self.write("valid.jsonl", [record("x", "Question", "Answer")])
        with self.assertRaises(ValueError):
            audit_corpus([path], near_duplicate_threshold=0)


if __name__ == "__main__":
    unittest.main()
