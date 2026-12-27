import json
import tempfile
import unittest
from pathlib import Path

from validate_multilingual_benchmark import validate_file, validate_record


class BenchmarkValidationTests(unittest.TestCase):
    def test_valid_pending_record(self):
        record = {
            "id": "hi-001",
            "language": "hi",
            "prompt": "जल चक्र क्या है?",
            "reference_answer": "जल चक्र पानी के लगातार घूमने की प्रक्रिया है।",
            "rubric": ["उत्तर वैज्ञानिक रूप से सही हो", "भाषा स्पष्ट हो"],
            "source": {"id": "original-authored", "license": "CC0-1.0", "attribution": "Created for Cluster AI benchmark"},
            "review_status": "pending",
        }
        self.assertEqual(validate_record(record, 1), [])

    def test_translation_task_requires_separate_translation_rubric(self):
        record = {
            "id": "fr-en-001", "language": "fr", "prompt": "Bonjour",
            "reference_answer": "Hello", "rubric": ["Clear response"],
            "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "pending", "evaluation_type": "translation",
        }
        self.assertTrue(any("translation_rubric" in error for error in validate_record(record, 1)))
        record["translation_rubric"] = ["Preserve meaning", "Use natural target-language phrasing"]
        self.assertEqual(validate_record(record, 1), [])

    def test_approved_requires_review_notes(self):
        record = {
            "id": "en-001", "language": "en", "prompt": "Define gravity.",
            "reference_answer": "Gravity is an attractive interaction between masses.",
            "rubric": ["Accurate"], "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "approved",
        }
        errors = validate_record(record, 1)
        self.assertTrue(any("review_notes" in error for error in errors))
        self.assertTrue(any("reviewer_id" in error for error in errors))
        self.assertTrue(any("reviewed_at" in error for error in errors))
        self.assertTrue(any("review_checklist" in error for error in errors))

    def test_approved_record_requires_complete_review_provenance(self):
        record = {
            "id": "en-002", "language": "en", "prompt": "Define gravity.",
            "reference_answer": "Gravity attracts masses.", "rubric": ["Accurate"],
            "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "approved", "review_notes": "Checked against the rubric.",
            "reviewer_id": "reviewer-alias-01", "reviewed_at": "2026-12-20",
            "review_checklist": {
                "language_quality": True, "factual_accuracy": True,
                "rubric_fit": True, "privacy": True, "rights": True,
            },
        }
        self.assertEqual(validate_record(record, 1), [])

    def test_approved_record_rejects_incomplete_checklist_and_bad_date(self):
        record = {
            "id": "en-003", "language": "en", "prompt": "Define gravity.",
            "reference_answer": "Gravity attracts masses.", "rubric": ["Accurate"],
            "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "approved", "review_notes": "Reviewed.",
            "reviewer_id": "alias", "reviewed_at": "20/12/2026",
            "review_checklist": {"language_quality": True},
        }
        errors = validate_record(record, 1)
        self.assertTrue(any("YYYY-MM-DD" in error for error in errors))
        self.assertTrue(any("factual_accuracy" in error for error in errors))

    def test_rejects_bad_language_and_empty_rubric(self):
        record = {
            "id": "bad-1", "language": "Hindi", "prompt": "Question?",
            "reference_answer": "Answer.", "rubric": [],
            "source": {"id": "x", "license": "CC0", "attribution": "x"},
            "review_status": "pending",
        }
        errors = validate_record(record, 1)
        self.assertTrue(any("language" in error for error in errors))
        self.assertTrue(any("rubric" in error for error in errors))

    def test_file_summary_and_duplicate_ids(self):
        record = {
            "id": "hi-001", "language": "hi", "prompt": "प्रश्न?",
            "reference_answer": "उत्तर।", "rubric": ["सही हो"],
            "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "pending",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "benchmark.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n" + json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            errors, summary = validate_file(path)
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["languages"], {"hi": 2})
        self.assertTrue(any("duplicate id" in error for error in errors))

    def test_require_approved_rejects_pending(self):
        record = {
            "id": "ur-001", "language": "ur", "prompt": "سوال؟",
            "reference_answer": "جواب۔", "rubric": ["درست ہو"],
            "source": {"id": "original", "license": "CC0-1.0", "attribution": "Original"},
            "review_status": "pending",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "benchmark.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            errors, _ = validate_file(path, require_approved=True)
        self.assertTrue(any("not approved" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
