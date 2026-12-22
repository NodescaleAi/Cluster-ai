import unittest

from cluster_ai.research import _ResultsParser, deep_search


class ResearchParserTests(unittest.TestCase):
    def test_extracts_search_result_title_and_url(self):
        parser = _ResultsParser()
        parser.feed('<a class="result__a" href="https://example.org/page">Example page</a>')
        self.assertEqual(parser.results[0]["title"], "Example page")
        self.assertEqual(parser.results[0]["url"], "https://example.org/page")

    def test_rejects_empty_or_oversized_query(self):
        for query in ("", " " * 3, "x" * 501):
            with self.subTest(query_length=len(query)), self.assertRaises(ValueError):
                deep_search(query)


if __name__ == "__main__":
    unittest.main()
