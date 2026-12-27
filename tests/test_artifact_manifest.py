import tempfile
import unittest
from pathlib import Path

from artifact_manifest import create_manifest, verify_manifest


class ArtifactManifestTests(unittest.TestCase):
    def test_manifest_verifies_files_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "report.json"
            artifact.write_text("{}\n", encoding="utf-8")
            manifest = create_manifest(root, [Path("report.json")])
            self.assertEqual(verify_manifest(root, manifest), [])
            artifact.write_text("changed\n", encoding="utf-8")
            self.assertTrue(any("integrity mismatch" in error for error in verify_manifest(root, manifest)))

    def test_manifest_rejects_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "inside root"):
                create_manifest(root, [Path("../outside")])
            errors = verify_manifest(root, {"schema_version": 1, "files": [{"path": "../escape", "sha256": "", "size_bytes": 0}]})
            self.assertTrue(any("escapes" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
