import tempfile
import unittest
from pathlib import Path

from cluster_ai.knowledge import document_count, save_sources, search_knowledge


class KnowledgeStoreTests(unittest.TestCase):
    def test_saves_and_retrieves_source_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "knowledge.sqlite3"
            count = save_sources([{
                "title": "Python documentation",
                "url": "https://docs.python.org/3/tutorial/",
                "page_text": "Python functions define reusable blocks of code.",
            }], db)
            self.assertEqual(count, 1)
            self.assertEqual(document_count(db), 1)
            results = search_knowledge("Python functions", db_path=db)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["url"], "https://docs.python.org/3/tutorial/")

    def test_rejects_non_http_sources_and_empty_content(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "knowledge.sqlite3"
            count = save_sources([
                {"url": "file:///etc/passwd", "page_text": "not allowed"},
                {"url": "https://example.org/empty", "page_text": ""},
            ], db)
            self.assertEqual(count, 0)
            self.assertEqual(document_count(db), 0)

    def test_empty_query_returns_no_results(self):
        self.assertEqual(search_knowledge(""), [])


if __name__ == "__main__":
    unittest.main()
