import unittest

from cluster_ai.tokenizer import ByteTokenizer


class ByteTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_round_trip_ascii(self):
        text = "Cluster AI from scratch."
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_round_trip_multiple_scripts(self):
        samples = [
            "नमस्ते दुनिया",
            "বাংলা ভাষা",
            "اردو زبان",
            "日本語",
            "한국어",
            "العربية",
            "English and हिंदी mixed",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_empty_text(self):
        self.assertEqual(self.tokenizer.encode(""), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_vocab_range(self):
        encoded = self.tokenizer.encode("Aन")
        self.assertTrue(all(0 <= token < self.tokenizer.vocab_size for token in encoded))

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)

    def test_rejects_non_integer_token_ids(self):
        for values in ([1.5], [True], ["65"]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.tokenizer.decode(values)

    def test_raw_utf8_preserves_composed_and_decomposed_forms(self):
        composed = "é"
        decomposed = "e\u0301"
        self.assertNotEqual(self.tokenizer.encode(composed), self.tokenizer.encode(decomposed))
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(composed)), composed)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(decomposed)), decomposed)

    def test_locale_dates_numerals_and_punctuation_round_trip(self):
        samples = ("2026-12-27", "२७/१२/२०२६", "٢٠٢٦/١٢/٢٧", "¿Qué tal? — नमस्ते!")
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(sample)), sample)

    def test_rejects_out_of_range_token_ids(self):
        for values in ([-1], [256]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.tokenizer.decode(values)

    def test_rejects_non_sequence_token_ids(self):
        with self.assertRaises(TypeError):
            self.tokenizer.decode(65)

    def test_serialization_is_checkpoint_compatible(self):
        config = self.tokenizer.to_dict()
        self.assertEqual(config, {"type": "utf8_byte", "vocab_size": 256})
        self.assertIsInstance(ByteTokenizer.from_dict(config), ByteTokenizer)

    def test_invalid_utf8_is_replaced_safely(self):
        self.assertEqual(self.tokenizer.decode([255]), "\ufffd")

    def test_seeded_random_unicode_round_trips(self):
        # Deterministic property-style coverage without an extra dependency.
        import random

        rng = random.Random(20261220)
        for case in range(500):
            chars = []
            for _ in range(rng.randrange(0, 40)):
                codepoint = rng.randrange(0x110000)
                while 0xD800 <= codepoint <= 0xDFFF:
                    codepoint = rng.randrange(0x110000)
                chars.append(chr(codepoint))
            sample = "".join(chars)
            with self.subTest(case=case):
                encoded = self.tokenizer.encode(sample)
                self.assertTrue(all(0 <= token <= 255 for token in encoded))
                self.assertEqual(self.tokenizer.decode(encoded), sample)

    def test_all_single_byte_values_decode_without_error(self):
        decoded = self.tokenizer.decode(list(range(256)))
        self.assertIsInstance(decoded, str)
        self.assertTrue(decoded)

    def test_decode_accepts_tuple_and_preserves_valid_utf8(self):
        sample = "हिंदी • English • العربية"
        self.assertEqual(
            self.tokenizer.decode(tuple(self.tokenizer.encode(sample))),
            sample,
        )


if __name__ == "__main__":
    unittest.main()
