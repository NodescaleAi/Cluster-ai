import json
import tempfile
import unittest
from pathlib import Path

from audit_language_coverage import audit_coverage


def row(item_id, language):
    return {
        "id": item_id,
        "language": language,
        "prompt": "Original test prompt",
        "reference_answer": "Original reference answer",
        "rubric": ["Factually correct", "Clear language"],
        "source": {"id": "fixture", "license": "CC0-1.0", "attribution": "Authored for tests"},
        "review_status": "approved",
        "review_notes": "Reviewed structural fixture.",
        "reviewer_id": "unit-test-reviewer",
        "reviewed_at": "2026-12-20",
        "review_checklist": {
            "language_quality": True,
            "factual_accuracy": True,
            "rubric_fit": True,
            "privacy": True,
            "rights": True,
        },
    }


class LanguageCoverageTests(unittest.TestCase):
    def test_passes_when_each_required_language_meets_minimum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            rows = [row("en-1", "en"), row("en-2", "en"), row("hi-1", "hi"), row("hi-2", "hi")]
            path.write_text("".join(json.dumps(item) + "\\n" for item in rows), encoding="utf-8")
            report = audit_coverage(path, ["en", "hi"], 2)
        self.assertEqual(report["status"], "coverage_pass")
        self.assertEqual(report["language_counts"], {"en": 2, "hi": 2})

    def test_reports_missing_language_without_claiming_proficiency(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            path.write_text(json.dumps(row("en-1", "en")) + "\\n", encoding="utf-8")
            report = audit_coverage(path, ["en", "hi"], 1)
        self.assertEqual(report["status"], "coverage_incomplete")
        self.assertEqual(report["languages_below_minimum"], ["hi"])
        self.assertTrue(any("does not measure" in item for item in report["limitations"]))

    def test_rejects_unapproved_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            item = row("en-1", "en")
            item["review_status"] = "pending"
            path.write_text(json.dumps(item) + "\\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_coverage(path, ["en"], 1)

    def test_rejects_nonpositive_minimum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            path.write_text(json.dumps(row("en-1", "en")) + "\\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_coverage(path, ["en"], 0)


if __name__ == "__main__":
    unittest.main()
