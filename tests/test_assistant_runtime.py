import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cluster_ai.assistant_runtime import answer_question
from cluster_ai.knowledge import document_count, search_knowledge


class AssistantRuntimeTests(unittest.TestCase):
    def test_auto_search_saves_sources_and_uses_local_checkpoint(self):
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
                       side_effect=lambda query, limit=3: search_knowledge(query, limit=limit, db_path=db)):
                result = answer_question("Explain the test question", lambda prompt: "Local answer.")
            self.assertEqual(result["provider"], "local_checkpoint")
            self.assertEqual(result["knowledge_mode"], "live")
            self.assertEqual(result["answer"], "Local answer.")
            self.assertEqual(result["saved"], 1)
            self.assertEqual(document_count(db), 1)

    def test_offline_mode_retrieves_saved_knowledge(self):
        source = {
            "title": "Cached source",
            "url": "https://example.com/cached",
            "content": "Cached knowledge for the offline test.",
        }
        with patch("cluster_ai.assistant_runtime._duckduckgo_search", return_value=[]), \
             patch("cluster_ai.assistant_runtime.search_knowledge", return_value=[source]):
            captured = {}
            def local_answer(prompt):
                captured["prompt"] = prompt
                return "Offline local answer."
            result = answer_question("offline test", local_answer)
        self.assertEqual(result["knowledge_mode"], "offline_cache")
        self.assertIn("Cached knowledge", captured["prompt"])
        self.assertEqual(result["sources"][0]["url"], source["url"])

    def test_no_teacher_environment_is_used(self):
        with patch.dict("os.environ", {
            "CLUSTERAI_TEACHER_ENDPOINT": "https://api.example.com/v1",
            "CLUSTERAI_TEACHER_MODEL": "remote-model",
            "CLUSTERAI_TEACHER_API_KEY": "not-used",
        }):
            with patch("cluster_ai.assistant_runtime._duckduckgo_search", return_value=[]), \
                 patch("cluster_ai.assistant_runtime.search_knowledge", return_value=[]):
                result = answer_question("Question?", lambda prompt: "Only local")
        self.assertEqual(result["provider"], "local_checkpoint")
        self.assertEqual(result["answer"], "Only local")

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            answer_question(" ", lambda prompt: "answer", search=False)


if __name__ == "__main__":
    unittest.main()
