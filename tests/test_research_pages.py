import unittest
from unittest.mock import patch
from cluster_ai.research_pages import _TextParser, fetch_page_text

class ResearchPageTests(unittest.TestCase):
    def test_parser_skips_script_and_navigation_content(self):
        parser = _TextParser()
        parser.feed("<html><nav>menu</nav><main>Useful <b>page</b> text<script>ignore()</script></main></html>")
        text = " ".join(parser.parts)
        self.assertIn("Useful", text)
        self.assertIn("page", text)
        self.assertNotIn("menu", text)
        self.assertNotIn("ignore", text)

    def test_rejects_non_public_or_non_http_urls_before_fetch(self):
        self.assertEqual(fetch_page_text("file:///etc/passwd"), "")
        self.assertEqual(fetch_page_text("http://127.0.0.1/private"), "")

if __name__ == "__main__":
    unittest.main()
