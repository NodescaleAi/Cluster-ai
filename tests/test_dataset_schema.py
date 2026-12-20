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

    def test_file_migration_writes_new_file_and_is_repeatable(self):
        import json
        import tempfile
        from pathlib import Path
        from migrate_native_dataset import migrate_file

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "legacy.jsonl"
            target = root / "v1.jsonl"
            source.write_text(json.dumps(self.record()) + "\\n", encoding="utf-8")
            self.assertEqual(migrate_file(source, target), 1)
            migrated = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(migrated["schema_version"], CURRENT_SCHEMA_VERSION)
            self.assertNotIn("schema_version", json.loads(source.read_text(encoding="utf-8")))
            self.assertEqual(migrate_file(target, root / "v1-again.jsonl"), 1)

    def test_file_migration_refuses_in_place_overwrite(self):
        import tempfile
        from pathlib import Path
        from migrate_native_dataset import migrate_file

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must differ"):
                migrate_file(path, path)


if __name__ == '__main__':
    unittest.main()
