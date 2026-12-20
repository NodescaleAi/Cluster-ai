import unittest

from benchmark_tokenizer import DEFAULT_SAMPLES, benchmark


class TokenizerBenchmarkTests(unittest.TestCase):
    def test_multilingual_benchmark_reports_valid_round_trip_and_rates(self):
        report = benchmark(DEFAULT_SAMPLES, iterations=2)
        self.assertEqual(report["benchmark"], "utf8-byte-tokenizer-v1")
        self.assertEqual(report["sample_count"], len(DEFAULT_SAMPLES))
        self.assertEqual(report["iterations"], 2)
        self.assertGreater(report["utf8_bytes_per_iteration"], 0)
        self.assertGreater(report["encode_bytes_per_second"], 0)
        self.assertGreater(report["decode_bytes_per_second"], 0)
        self.assertTrue(report["round_trip_passed"])
        self.assertTrue(report["timings_are_environment_specific"])

    def test_rejects_invalid_benchmark_inputs(self):
        for samples, iterations in (([], 1), ([""], 1), (["ok"], 0), (["ok"], True)):
            with self.subTest(samples=samples, iterations=iterations):
                with self.assertRaises(ValueError):
                    benchmark(samples, iterations)


if __name__ == "__main__":
    unittest.main()
