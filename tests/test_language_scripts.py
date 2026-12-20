import json
import tempfile
import unittest
from pathlib import Path

from audit_language_scripts import audit_file


class LanguageScriptAuditTests(unittest.TestCase):
    def write_records(self, records):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "data.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        return path

    def record(self, language, text):
        return {"metadata": {"language": language}, "messages": [{"role": "user", "content": text}]}

    def test_reports_hindi_devanagari_and_romanized_warning(self):
        path = self.write_records([
            self.record("hi", "नमस्ते दुनिया"),
            self.record("hi", "Namaste duniya"),
            self.record("en", "Hello world"),
            self.record("hinglish", "Namaste, how are you?"),
        ])
        report = audit_file(path)
        self.assertGreater(report["languages"]["hi"]["letter_counts_by_script"]["Devanagari"], 0)
        self.assertTrue(any("romanized Hindi" in warning for warning in report["warnings"]))
        self.assertEqual(report["languages"]["hinglish"]["dominant_script"], "Latin")

    def test_missing_language_tag_is_reported(self):
        path = self.write_records([{"metadata": {}, "messages": [{"content": "Hello"}]}])
        report = audit_file(path)
        self.assertEqual(report["records_missing_language_tag"], [1])

    def test_empty_file_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_file(path)


if __name__ == "__main__":
    unittest.main()
