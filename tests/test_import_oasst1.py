import unittest

from import_oasst1 import convert_messages


def row(message_id, parent_id, role, text, tree="tree-1", rank=0):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree,
        "role": role,
        "text": text,
        "lang": "en",
        "deleted": False,
        "review_result": True,
        "synthetic": False,
        "review_count": 3,
        "rank": rank,
        "labels": {
            name: {"value": 0.0, "count": 3}
            for name in (
                "spam", "lang_mismatch", "pii", "not_appropriate",
                "hate_speech", "sexual_content", "violence",
            )
        },
    }


class OASSTImportTests(unittest.TestCase):
    def test_reconstructs_clean_human_dialogue_and_marks_pending(self):
        rows = [
            row("u1", None, "prompter", "Hello"),
            row("a1", "u1", "assistant", "Hi there."),
        ]
        records, stats = convert_messages(rows)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["messages"], [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
        ])
        self.assertEqual(records[0]["metadata"]["review_status"], "pending_human_review")
        self.assertEqual(stats["conversations_emitted"], 1)

    def test_excludes_synthetic_messages(self):
        user = row("u1", None, "prompter", "Hello")
        assistant = row("a1", "u1", "assistant", "Generated")
        assistant["synthetic"] = True
        records, _ = convert_messages([user, assistant])
        self.assertEqual(records, [])

    def test_excludes_messages_with_pii_flag(self):
        user = row("u1", None, "prompter", "Hello")
        assistant = row("a1", "u1", "assistant", "Answer")
        assistant["labels"]["pii"]["value"] = 1.0
        records, _ = convert_messages([user, assistant])
        self.assertEqual(records, [])

    def test_excludes_deleted_or_unreviewed_messages(self):
        user = row("u1", None, "prompter", "Hello")
        assistant = row("a1", "u1", "assistant", "Answer")
        assistant["review_result"] = False
        records, _ = convert_messages([user, assistant])
        self.assertEqual(records, [])

    def test_keeps_conversation_paths_separate(self):
        rows = [
            row("u1", None, "prompter", "Question"),
            row("a1", "u1", "assistant", "Answer one", rank=0),
            row("a2", "u1", "assistant", "Answer two", rank=1),
        ]
        records, _ = convert_messages(rows)
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0]["messages"][1]["content"], records[1]["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
