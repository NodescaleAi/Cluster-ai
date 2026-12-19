import tempfile
import unittest
from pathlib import Path

from build_training_slice import collect_language, paragraphs


class TrainingSliceTests(unittest.TestCase):
    def test_paragraphs_stream_blank_line_separated_text(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "hi.txt"
            source.write_text("पहला वाक्य।\nदूसरी पंक्ति।\n\nअगला अनुच्छेद।\n", encoding="utf-8")
            self.assertEqual(list(paragraphs(source)), ["पहला वाक्य। दूसरी पंक्ति।", "अगला अनुच्छेद।"])

    def test_language_tag_is_added_and_utf8_limit_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "en.txt"
            source.write_text("A short original paragraph.\n\nA second paragraph.\n", encoding="utf-8")
            selected = collect_language(source, 128)
            self.assertTrue(all(item.startswith("### Language: en\n") for item in selected))
            self.assertLessEqual(sum(len((item + "\n\n").encode("utf-8")) for item in selected), 128)

    def test_raises_when_no_paragraph_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "en.txt"
            source.write_text("x" * 200, encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_language(source, 128)


if __name__ == "__main__":
    unittest.main()
