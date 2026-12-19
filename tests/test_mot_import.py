import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from fetch_mot_subset import article_paragraphs, convert_archive, safe_member_name


class MotImportTests(unittest.TestCase):
    def test_extracts_only_nonempty_string_paragraphs(self):
        document = {"paragraphs": ["  Hello  ", "", "नमस्ते", None, 42], "title": "ignored"}
        self.assertEqual(list(article_paragraphs(document)), ["Hello", "नमस्ते"])

    def test_non_document_has_no_paragraphs(self):
        self.assertEqual(list(article_paragraphs(["not", "a", "document"])), [])

    def test_rejects_parent_and_absolute_paths(self):
        self.assertFalse(safe_member_name("../outside.json"))
        self.assertFalse(safe_member_name("/absolute/file.json"))
        self.assertTrue(safe_member_name("release/ben/article/item.json"))

    def test_converts_article_paragraphs_and_skips_other_types(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "sample.tgz"
            output_path = root / "bn.txt"
            article = json.dumps({"paragraphs": ["বাংলা অনুচ্ছেদ", "Second paragraph"]}).encode("utf-8")
            video = json.dumps({"paragraphs": ["This should be skipped"]}).encode("utf-8")
            with tarfile.open(archive_path, "w:gz") as archive:
                import io
                article_info = tarfile.TarInfo("site/article/doc.json")
                article_info.size = len(article)
                archive.addfile(article_info, io.BytesIO(article))
                video_info = tarfile.TarInfo("site/video/doc.json")
                video_info.size = len(video)
                archive.addfile(video_info, io.BytesIO(video))
            count, byte_count = convert_archive(archive_path, "ben", output_path)
            self.assertEqual(count, 2)
            self.assertEqual(byte_count, len("বাংলা অনুচ্ছেদ".encode("utf-8")) + len(b"Second paragraph"))
            content = output_path.read_text(encoding="utf-8")
            self.assertIn("বাংলা অনুচ্ছেদ", content)
            self.assertNotIn("This should be skipped", content)


if __name__ == "__main__":
    unittest.main()
