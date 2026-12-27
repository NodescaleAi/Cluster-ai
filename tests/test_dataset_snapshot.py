import hashlib
import tempfile
import unittest
from pathlib import Path

from cluster_ai.dataset_snapshot import capture_dataset


class DatasetSnapshotTests(unittest.TestCase):
    def test_snapshot_keeps_exact_bytes_after_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset.jsonl"
            source.write_bytes(b'{"record":1}\n')
            snapshot = capture_dataset(source)
            source.write_bytes(b'{"record":2}\n')

            self.assertEqual(snapshot.content, b'{"record":1}\n')
            self.assertEqual(snapshot.sha256, hashlib.sha256(snapshot.content).hexdigest())
            self.assertEqual(snapshot.byte_count, len(snapshot.content))
            self.assertEqual(snapshot.path, str(source.resolve()))

    def test_manifest_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset.txt"
            source.write_text("dataset", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "snapshot hash mismatch"):
                capture_dataset(source, "0" * 64)

    def test_directory_is_not_a_dataset_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                capture_dataset(directory)


if __name__ == "__main__":
    unittest.main()
