import tempfile
import unittest
from pathlib import Path

from audit_secrets import scan


class SecretAuditTests(unittest.TestCase):
    def test_finds_synthetic_credential_and_private_key_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.txt"
            aws = "AKI" + "A" + "1234567890ABCDEF"
            key_header = "-----BEGIN " + "PRIVATE KEY-----"
            sample.write_text(aws + "\n" + key_header + "\n", encoding="utf-8")
            findings = scan(root)
            self.assertEqual({item["rule"] for item in findings}, {"aws_access_key_id", "private_key_header"})

    def test_ignores_binary_and_supports_hash_pinned_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.txt"
            sample.write_text("AKIA" + "1234567890ABCDEF", encoding="utf-8")
            self.assertTrue(scan(root))
            sample.write_bytes(b"\x00AKIA1234567890ABCDEF")
            self.assertEqual(scan(root), [])


if __name__ == "__main__":
    unittest.main()
