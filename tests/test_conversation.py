import unittest

from cluster_ai.conversation import END_MARKER, extract_assistant_reply, format_messages


class ConversationFormattingTests(unittest.TestCase):
    def test_format_roles_and_assistant_prefix(self):
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        self.assertEqual(
            format_messages(messages, add_assistant_prefix=True),
            "### System:\nBe helpful.\n### User:\nHello\n### Assistant:\nHi there\n"
            + END_MARKER + "\n### Assistant:",
        )

    def test_rejects_unknown_role(self):
        with self.assertRaises(ValueError):
            format_messages([{"role": "tool", "content": "x"}])

    def test_rejects_empty_content(self):
        with self.assertRaises(ValueError):
            format_messages([{"role": "user", "content": "  "}])

    def test_extracts_first_assistant_turn(self):
        generated = "Hello!\n" + END_MARKER + "\n### User:\nNext question"
        self.assertEqual(extract_assistant_reply(generated), "Hello!")

    def test_extracts_without_next_turn(self):
        self.assertEqual(extract_assistant_reply("  नमस्ते  "), "नमस्ते")


if __name__ == "__main__":
    unittest.main()
