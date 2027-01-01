"""Regression tests for PDF sentence highlighting markup."""

import unittest

from reports.report_generator import _highlighted_essay_markup


class TestPdfHighlighting(unittest.TestCase):
    def test_suspicious_sentence_gets_background_markup(self):
        markup = _highlighted_essay_markup(
            "An original sentence. A suspicious sentence that wraps across lines.",
            {"A suspicious sentence that wraps across lines."},
        )
        self.assertEqual(len(markup), 2)
        self.assertNotIn("backColor", markup[0])
        self.assertIn('backColor="#fff2a8"', markup[1])

    def test_markup_escapes_untrusted_text(self):
        markup = _highlighted_essay_markup(
            "A <script>alert(1)</script> copied sentence.",
            {"A <script>alert(1)</script> copied sentence."},
        )
        self.assertNotIn("<script>", markup[0])
        self.assertIn("&lt;script&gt;", markup[0])
        self.assertIn('backColor="#fff2a8"', markup[0])


if __name__ == "__main__":
    unittest.main()
