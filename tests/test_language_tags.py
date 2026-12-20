import unittest

from cluster_ai.language_tags import is_well_formed_language_tag


class LanguageTagTests(unittest.TestCase):
    def test_accepts_project_tags_and_common_bcp47_forms(self):
        for tag in ("en", "hi", "hinglish", "en-US", "zh-Hans", "sr-Latn-RS"):
            with self.subTest(tag=tag):
                self.assertTrue(is_well_formed_language_tag(tag))

    def test_rejects_malformed_tags(self):
        for tag in ("", "e", "en--US", "-hi", "en_US", "en-"):
            with self.subTest(tag=tag):
                self.assertFalse(is_well_formed_language_tag(tag))


if __name__ == "__main__":
    unittest.main()
