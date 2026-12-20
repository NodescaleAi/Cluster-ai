import unittest

from cluster_ai.generation_metrics import generation_diagnostics


class GenerationDiagnosticsTests(unittest.TestCase):
    def test_empty_generation_has_zeroed_metrics(self):
        report = generation_diagnostics([])
        self.assertEqual(report["generated_token_count"], 0)
        self.assertEqual(report["unique_token_ratio"], 0.0)
        self.assertEqual(report["repeated_bigram_fraction"], 0.0)

    def test_repetition_is_reported_without_quality_claim(self):
        report = generation_diagnostics([1, 2, 1, 2, 1, 2])
        self.assertEqual(report["generated_token_count"], 6)
        self.assertGreater(report["repeated_bigram_fraction"], 0)
        self.assertGreater(report["repeated_trigram_fraction"], 0)
        self.assertEqual(
            report["interpretation"],
            "descriptive_only_not_a_semantic_quality_score",
        )

    def test_unique_sequence_has_no_repeated_ngrams(self):
        report = generation_diagnostics([1, 2, 3, 4, 5])
        self.assertEqual(report["unique_token_ratio"], 1.0)
        self.assertEqual(report["repeated_bigram_fraction"], 0.0)
        self.assertEqual(report["repeated_trigram_fraction"], 0.0)

    def test_rejects_invalid_token_ids(self):
        with self.assertRaises(ValueError):
            generation_diagnostics([1, -1])


if __name__ == "__main__":
    unittest.main()
