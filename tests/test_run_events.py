import json
import tempfile
import unittest
from pathlib import Path

from cluster_ai.run_events import RunEventLogger, classify_failure
from cluster_ai.resource_preflight import estimate_required_disk_bytes


class RunEventTests(unittest.TestCase):
    def test_events_use_stable_fields_and_append_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            logger = RunEventLogger(path, run_id="run-test")
            logger.emit("run_started", step=0, details={"device": "cpu"})
            logger.emit("run_completed", step=1)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["event"] for row in rows], ["run_started", "run_completed"])
            self.assertTrue(all(row["run_id"] == "run-test" and row["schema_version"] == 1 for row in rows))

    def test_failure_taxonomy_and_space_estimate(self):
        self.assertEqual(classify_failure(ValueError("bad input")), "input_or_configuration")
        self.assertEqual(estimate_required_disk_bytes(100, 50, reserve_bytes=10), 2110)
        with self.assertRaises(ValueError):
            estimate_required_disk_bytes(-1, 0)


if __name__ == "__main__":
    unittest.main()
