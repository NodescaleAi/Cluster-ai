import json
import tempfile
import unittest
from pathlib import Path

from audit_native_coverage import build_report


class NativeCoverageTests(unittest.TestCase):
    def test_reports_languages_topics_scripts_and_review_warnings(self):
        records = [
            {"metadata": {"example_id": "a", "language": "en",
                          "review_status": "pending_human_review",
                          "topic_tags": ["ai_fundamentals"],
                          "topic_tag_status": "proposed_pending_human_review"},
             "messages": [{"role": "user", "content": "Hello"},
                          {"role": "assistant", "content": "A useful answer."}]},
            {"metadata": {"example_id": "b", "language": "hi",
                          "review_status": "pending_human_review",
                          "topic_tags": ["assistant_behavior"],
                          "topic_tag_status": "proposed_pending_human_review"},
             "messages": [{"role": "user", "content": "Namaste"},
                          {"role": "assistant", "content": "Hindi in Latin script."}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("\n".join(json.dumps(x) for x in records), encoding="utf-8")
            report = build_report(path)
        self.assertEqual(report["total_records"], 2)
        self.assertEqual(report["language_counts"], {"en": 1, "hi": 1})
        self.assertEqual(report["topic_counts"]["ai_fundamentals"], 1)
        self.assertGreater(report["script_letter_counts"]["Latin"], 0)
        self.assertTrue(any("no Devanagari" in warning for warning in report["warnings"]))
        self.assertTrue(any("Not all records" in warning for warning in report["warnings"]))

    def test_rejects_unknown_topic_tag(self):
        record = {"metadata": {"topic_tags": ["made_up"]},
                  "messages": [{"role": "assistant", "content": "Hi"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported topic"):
                build_report(path)


if __name__ == "__main__":
    unittest.main()
