"""Regression tests for PDF sentence highlighting markup."""

import unittest

from reports.report_generator import _highlighted_essay_markup, generate_pdf_report


class TestPdfHighlighting(unittest.TestCase):
    def test_suspicious_sentence_gets_background_markup(self):
        markup = _highlighted_essay_markup(
            "An original sentence. A suspicious sentence that wraps across lines.",
            {"A suspicious sentence that wraps across lines."},
        )
        self.assertEqual(len(markup), 2)
        self.assertNotIn("backColor", markup[0])
        self.assertIn('backColor="#fff2a8"', markup[1])


    def test_pdf_report_builds_with_highlighted_wrapped_sentence(self):
        essay = (
            "An original opening sentence. "
            "A copied sentence that is deliberately long enough to wrap onto "
            "multiple lines in a normal A4 report."
        )
        copied = (
            "A copied sentence that is deliberately long enough to wrap onto "
            "multiple lines in a normal A4 report."
        )
        analysis = {
            "summary": {
                "overall_similarity_indicator": 35.0,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
                "model_flagged_count": 0,
                "scoring_method": "Suspicious-text coverage indicator.",
            },
            "sentences": [
                {
                    "category": "exact match",
                    "submitted_sentence": copied,
                    "reference_name": "Reference A",
                    "matched_passage": copied,
                    "similarity_measurements": {},
                }
            ],
        }
        pdf_bytes = generate_pdf_report(
            "sample.txt",
            analysis,
            essay_text=essay,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1000)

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
