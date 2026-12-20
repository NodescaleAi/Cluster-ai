import unittest

from validate_conversation_dataset import validate_record


def approved_record(license_value):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "license": license_value,
            "permission_basis": "created_by_contributor",
            "review_status": "approved",
        },
        "messages": [
            {"role": "user", "content": "What is a test?"},
            {"role": "assistant", "content": "A test checks expected behavior."},
        ],
    }


class DatasetRightsGateTests(unittest.TestCase):
    def test_strict_validation_rejects_pending_license_even_if_approved(self):
        record = approved_record(
            "All rights reserved; redistribution license pending project-owner decision"
        )
        errors, _ = validate_record(record, require_approved=True)
        self.assertIn("metadata.license has an unresolved rights decision", errors)

    def test_strict_validation_accepts_resolved_project_owned_license_declaration(self):
        record = approved_record("Project-owned original content; internal model training permitted")
        errors, _ = validate_record(record, require_approved=True)
        self.assertEqual(errors, [])

    def test_exploratory_validation_can_inspect_pending_record(self):
        record = approved_record(
            "All rights reserved; redistribution license pending project-owner decision"
        )
        record["metadata"]["review_status"] = "pending_human_review"
        errors, _ = validate_record(record, require_approved=False)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
