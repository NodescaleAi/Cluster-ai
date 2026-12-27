import unittest

from benchmark_inference import benchmark
from cluster_ai.resource_preflight import estimate_inference_memory_bytes


class InferenceBenchmarkTests(unittest.TestCase):
    def test_reports_latency_throughput_and_memory_estimate(self):
        report = benchmark(iterations=1, prompt_tokens=8, generated_tokens=2, threads=1)
        self.assertGreater(report["mean_first_token_latency_seconds"], 0)
        self.assertGreater(report["generated_tokens_per_second"], 0)
        self.assertGreater(report["estimated_peak_memory_bytes"], 0)
        self.assertTrue(report["timings_are_environment_specific"])

    def test_synthetic_workload_rejects_large_allocations(self):
        with self.assertRaisesRegex(ValueError, "capped at 1024"):
            benchmark(iterations=1, prompt_tokens=2048, generated_tokens=2)

    def test_memory_estimator_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            estimate_inference_memory_bytes({"vocab_size": 256})


if __name__ == "__main__":
    unittest.main()
