import unittest
from unittest.mock import patch
from cluster_ai.research_answer import research_answer

class ResearchAnswerTests(unittest.TestCase):
    @patch("cluster_ai.research_answer.fetch_page_text")
    @patch("cluster_ai.research_answer.deep_search")
    def test_citations(self, search, fetch):
        search.return_value = [{"title": "Python", "url": "https://example.com/python"}]
        fetch.return_value = "Python is a programming language used for many different applications."
        answer = research_answer("What is Python?")
        self.assertIn("[1]", answer)
        self.assertIn("https://example.com/python", answer)

    @patch("cluster_ai.research_answer.deep_search", return_value=[])
    def test_no_results(self, search):
        self.assertIn("No relevant", research_answer("unknown subject"))

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            research_answer(" ")
