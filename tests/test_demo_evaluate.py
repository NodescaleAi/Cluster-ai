import json
import tempfile
import unittest
from pathlib import Path

from demo_evaluate import load_prompts, repetition_ratio


class DemoEvaluationTests(unittest.TestCase):
    def test_loads_multilingual_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                json.dumps({"id": "a", "language": "en", "prompt": "Hello"}) + "\n"
                + json.dumps({"id": "b", "language": "hi", "prompt": "नमस्ते"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual([item["id"] for item in load_prompts(path)], ["a", "b"])

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            row = {"id": "same", "language": "en", "prompt": "Hello"}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_prompts(path)

    def test_repetition_ratio(self):
        self.assertEqual(repetition_ratio("one two one two"), 0.5)
        self.assertEqual(repetition_ratio("one"), 0.0)

    def test_character_ngram_repetition_ratio_detects_loops(self):
        from demo_evaluate import character_ngram_repetition_ratio
        self.assertGreater(character_ngram_repetition_ratio("abcdabcdabcd"), 0.0)
        self.assertEqual(character_ngram_repetition_ratio("hi"), 0.0)

    def test_diagnose_answer_flags_unicode_and_role_marker_leaks(self):
        from demo_evaluate import diagnose_answer
        result = diagnose_answer("hello \\ufffd ### User:")
        self.assertEqual(result["replacement_character_count"], 1)
        self.assertIn("conversation_marker_leak", result["flags"])
        self.assertIn("unicode_replacement_character", result["flags"])

    def test_diagnose_empty_answer(self):
        from demo_evaluate import diagnose_answer
        self.assertIn("empty", diagnose_answer("   ")["flags"])


if __name__ == "__main__":
    unittest.main()
