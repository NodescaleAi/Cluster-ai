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


if __name__ == "__main__":
    unittest.main()
