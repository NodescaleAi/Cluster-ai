import unittest

from fetch_mot_subset import article_paragraphs, safe_member_name


class MotImportTests(unittest.TestCase):
    def test_extracts_only_nonempty_string_paragraphs(self):
        document = {
            "paragraphs": ["  Hello  ", "", "नमस्ते", None, 42],
            "title": "ignored",
        }
        self.assertEqual(list(article_paragraphs(document)), ["Hello", "नमस्ते"])

    def test_non_document_has_no_paragraphs(self):
        self.assertEqual(list(article_paragraphs(["not", "a", "document"])), [])

    def test_rejects_parent_and_absolute_paths(self):
        self.assertFalse(safe_member_name("../outside.json"))
        self.assertFalse(safe_member_name("/absolute/file.json"))
        self.assertTrue(safe_member_name("release/ben/article/item.json"))


if __name__ == "__main__":
    unittest.main()
