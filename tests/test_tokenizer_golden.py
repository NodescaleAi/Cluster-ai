"""Golden compatibility fixtures for the fixed UTF-8 byte tokenizer."""

import json
from pathlib import Path
import unittest

from cluster_ai.tokenizer import ByteTokenizer


class TokenizerGoldenFixtureTests(unittest.TestCase):
    def test_versioned_golden_cases_remain_byte_compatible(self):
        fixture_path = Path(__file__).parent / "fixtures" / "tokenizer_golden_v1.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        tokenizer = ByteTokenizer.from_dict(fixture["tokenizer"])

        self.assertEqual(fixture["tokenizer"], {"type": "utf8_byte", "vocab_size": 256})
        self.assertGreaterEqual(len(fixture["cases"]), 3)
        for case in fixture["cases"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(tokenizer.encode(case["text"]), case["token_ids"])
                self.assertEqual(tokenizer.decode(case["token_ids"]), case["text"])


if __name__ == "__main__":
    unittest.main()
