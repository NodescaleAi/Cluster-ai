import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cluster_ai.assistant_runtime import answer_question
from cluster_ai.knowledge import document_count, search_knowledge


class AssistantRuntimeTests(unittest.TestCase):
    def test_auto_search_saves_sources_and_uses_local_fallback(self):
        source = {
            "title": "Example source",
            "url": "https://example.com/article",
            "snippet": "A useful fact for the test question.",
            "page_text": "A useful fact for the test question.",
            "domain": "example.com",
        }
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "knowledge.sqlite3"
            with patch("cluster_ai.assistant_runtime._duckduckgo_search", return_value=[source]), \
                 patch("cluster_ai.assistant_runtime.save_sources",
                       side_effect=lambda rows: __import__("cluster_ai.knowledge", fromlist=["save_sources"]).save_sources(rows, db_path=db)), \
                 patch("cluster_ai.assistant_runtime.search_knowledge",
                       side_effect=lambda query, limit=3: search_knowledge(query, limit=limit, db_path=db)), \
                 patch("cluster_ai.assistant_runtime._teacher_answer", return_value=None):
                result = answer_question("Explain the test question", lambda prompt: "Local answer.")
            self.assertEqual(result["provider"], "local_checkpoint")
            self.assertEqual(result["answer"], "Local answer.")
            self.assertEqual(result["saved"], 1)
            self.assertEqual(document_count(db), 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            answer_question(" ", lambda prompt: "answer", search=False)

    def test_teacher_api_answer_is_preferred(self):
        source = {"title": "Source", "url": "https://example.com", "snippet": "Evidence"}
        with patch("cluster_ai.assistant_runtime._duckduckgo_search", return_value=[source]), \
             patch("cluster_ai.assistant_runtime.save_sources", return_value=1), \
             patch("cluster_ai.assistant_runtime._teacher_answer", return_value="Teacher answer"):
            result = answer_question("Question?", lambda prompt: "Local answer")
        self.assertEqual(result["provider"], "teacher_api")
        self.assertEqual(result["answer"], "Teacher answer")

    def test_remote_teacher_without_api_key_uses_local_fallback(self):
        source = {"title": "Source", "url": "https://example.com", "snippet": "Evidence"}
        with patch.dict("os.environ", {
            "CLUSTERAI_TEACHER_ENDPOINT": "https://api.example.com/v1",
            "CLUSTERAI_TEACHER_MODEL": "test-model",
        }, clear=True), \
             patch("cluster_ai.assistant_runtime._duckduckgo_search", return_value=[source]), \
             patch("cluster_ai.assistant_runtime.save_sources", return_value=1), \
             patch("cluster_ai.assistant_runtime.urlopen") as remote_request:
            result = answer_question("Question?", lambda prompt: "Local answer")
        remote_request.assert_not_called()
        self.assertEqual(result["provider"], "local_checkpoint")
        self.assertEqual(result["answer"], "Local answer")


if __name__ == "__main__":
    unittest.main()
