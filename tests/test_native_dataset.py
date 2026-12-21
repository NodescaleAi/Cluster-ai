import json
import unittest
from pathlib import Path


class NativeDatasetTests(unittest.TestCase):
    def test_native_seed_has_original_project_owner_approved_records(self):
        path = Path(__file__).resolve().parents[1] / "data" / "native" / "cluster_native_v1.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 30)
        ids = set()
        languages = set()
        for row in rows:
            metadata = row["metadata"]
            self.assertEqual(metadata["dataset_id"], "cluster-native-v1")
            self.assertEqual(metadata["review_status"], "approved")
            self.assertEqual(metadata["topic_tag_status"], "human_reviewed")
            self.assertEqual(metadata["review_audit"]["reviewer_alias"], "project_owner")
            self.assertEqual(metadata["review_audit"]["decision"], "approve")
            self.assertTrue(all(metadata["review_checklist"].values()))
            self.assertIn(metadata["language"], {"en", "hi", "hinglish"})
            self.assertIn("Original seed conversation authored specifically", metadata["source"])
            self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
            self.assertTrue(all(m["content"].strip() for m in row["messages"]))
            self.assertNotIn(metadata["example_id"], ids)
            ids.add(metadata["example_id"])
            languages.add(metadata["language"])
        self.assertEqual(languages, {"en", "hi", "hinglish"})


if __name__ == "__main__":
    unittest.main()
