import json, tempfile, unittest
from pathlib import Path
from pre_review_native_dataset import review_file

def row(example_id, text="What is AI?", answer="AI is a field of computer science."):
    return {"metadata": {"dataset_id": "cluster-native-v1", "example_id": example_id,
        "source": "Original seed conversation authored specifically for the Cluster AI project",
        "license": "All rights reserved; redistribution license pending project-owner decision",
        "permission_basis": "created_by_contributor", "review_status": "pending_human_review",
        "language": "en"},
        "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]}

class NativePreReviewTests(unittest.TestCase):
    def run_report(self, rows):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "native.jsonl"
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        return review_file(path)

    def test_never_approves_or_modifies_pending_records(self):
        original = row("ex-1")
        report = self.run_report([original])
        self.assertEqual(report["records_approved"], 0)
        self.assertFalse(report["source_modified"])
        self.assertEqual(original["metadata"]["review_status"], "pending_human_review")
        self.assertEqual(report["issues"][0]["triage"], "needs_human_review")

    def test_flags_contact_data_and_secrets(self):
        item = row("ex-2", "Contact person@example.com or +1 212 555 0199")
        item["messages"][1]["content"] = "Token: " + "ghp" + "_123456789012345678901234"
        findings = " ".join(self.run_report([item])["issues"][0]["findings"])
        self.assertIn("possible email address", findings)
        self.assertIn("possible phone number", findings)
        self.assertIn("possible API key or access token", findings)

    def test_flags_duplicate_conversation_content(self):
        report = self.run_report([row("ex-3"), row("ex-4")])
        self.assertTrue(any("Duplicate:" in f for f in report["issues"][1]["findings"]))

    def test_invalid_json_is_reported(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "bad.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        report = review_file(path)
        self.assertEqual(report["records_approved"], 0)
        self.assertIn("Invalid JSON", report["issues"][0]["findings"][0])

if __name__ == "__main__":
    unittest.main()
