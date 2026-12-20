import unittest

from cluster_ai.dataset_schema import CURRENT_SCHEMA_VERSION, migrate_record, validate_schema


class DatasetSchemaTests(unittest.TestCase):
    def record(self):
        return {"metadata": {"example_id": "native-1"}, "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]}

    def test_legacy_record_migrates_without_mutating_source(self):
        original = self.record()
        migrated = migrate_record(original)
        self.assertEqual(migrated["schema_version"], CURRENT_SCHEMA_VERSION)
        self.assertNotIn("schema_version", original)
        self.assertEqual(migrated["metadata"], original["metadata"])
        self.assertEqual(migrated["messages"], original["messages"])

    def test_current_record_is_stable(self):
        current = self.record()
        current["schema_version"] = CURRENT_SCHEMA_VERSION
        self.assertEqual(migrate_record(current), current)

    def test_future_and_invalid_versions_are_rejected(self):
        for version in (0, 2, "1", True):
            with self.subTest(version=version):
                record = self.record()
                record["schema_version"] = version
                with self.assertRaises(ValueError):
                    migrate_record(record)

    def test_schema_validation_reports_missing_fields(self):
        self.assertTrue(validate_schema(self.record()))


if __name__ == '__main__':
    unittest.main()
