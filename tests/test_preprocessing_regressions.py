"""Regression tests for sentence splitting and whitespace preservation."""

import unittest

from src.preprocessing import clean_text, split_sentences


class TestSentenceSplittingRegressions(unittest.TestCase):
    def test_splits_sentences_before_lowercase_words(self):
        self.assertEqual(
            split_sentences("First sentence. second sentence! third?"),
            ["First sentence.", "second sentence!", "third?"],
        )

    def test_preserves_paragraph_boundaries(self):
        self.assertEqual(
            split_sentences("First paragraph without punctuation\nSecond paragraph."),
            ["First paragraph without punctuation", "Second paragraph."],
        )

    def test_does_not_split_common_abbreviations_or_decimals(self):
        self.assertEqual(
            split_sentences("Dr. Smith measured 3.14 cm. He recorded it."),
            ["Dr. Smith measured 3.14 cm.", "He recorded it."],
        )

    def test_handles_empty_text_and_null_bytes(self):
        self.assertEqual(split_sentences("  \n  "), [])
        self.assertEqual(split_sentences("Alpha.\x00 Beta."), ["Alpha.", "Beta."])

    def test_clean_text_remains_whitespace_normalized(self):
        self.assertEqual(clean_text("A\n\nB\tC"), "A B C")


if __name__ == "__main__":
    unittest.main()
