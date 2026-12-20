import json
import tempfile
import unittest
from pathlib import Path

from audit_multilingual_encoding import audit


class MultilingualEncodingAuditTests(unittest.TestCase):
    def run_audit(self, records):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "eval.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in records), encoding="utf-8")
        return audit(path)

    def test_round_trips_english_hindi_and_hinglish(self):
        records = [
            {"metadata": {"language": "en"}, "messages": [{"role": "user", "content": "Hello world"}]},
            {"metadata": {"language": "hi"}, "messages": [{"role": "assistant", "content": "नमस्ते दुनिया"}]},
            {"metadata": {"language": "hinglish"}, "messages": [{"role": "user", "content": "Namaste, kaise ho?"}]},
        ]
        report = self.run_audit(records)
        self.assertTrue(report["encoding_integrity_passed"])
        self.assertEqual(report["records_with_exact_round_trip"], 3)
        self.assertEqual(report["language_counts"], {"en": 1, "hi": 1, "hinglish": 1})

    def test_flags_unknown_language_label(self):
        report = self.run_audit([
            {"metadata": {"language": "xx"}, "messages": [{"role": "user", "content": "text"}]}
        ])
        self.assertFalse(report["encoding_integrity_passed"])
        self.assertIn("unknown language label: xx", [item["issue"] for item in report["issues"]])

    def test_flags_missing_language_and_invalid_message(self):
        report = self.run_audit([
            {"metadata": {}, "messages": [{"role": "user", "content": 123}]}
        ])
        self.assertFalse(report["encoding_integrity_passed"])
        self.assertGreaterEqual(len(report["issues"]), 2)

    def test_empty_file_fails(self):
        report = self.run_audit([])
        self.assertFalse(report["encoding_integrity_passed"])


if __name__ == "__main__":
    unittest.main()
