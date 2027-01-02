"""Regression tests for document-level similarity coverage."""

import unittest

from src.evaluation import summarize_analysis


class TestEvaluationSummary(unittest.TestCase):
    def test_duplicate_flags_do_not_inflate_word_coverage(self):
        essay = "This is one sentence. This is another sentence."
        results = [
            {"category": "exact match", "submitted_sentence": "This is one sentence."},
            {"category": "exact match", "submitted_sentence": "This is one sentence."},
        ]
        summary = summarize_analysis(results, essay)
        self.assertEqual(summary["suspicious_count"], 2)
        self.assertEqual(summary["suspicious_word_count"], 4)
        self.assertLessEqual(summary["overall_similarity_indicator"], 100.0)

    def test_empty_essay_has_zero_coverage(self):
        summary = summarize_analysis(
            [{"category": "potential paraphrase", "submitted_sentence": "Any sentence"}], ""
        )
        self.assertEqual(summary["overall_similarity_indicator"], 0.0)


if __name__ == "__main__":
    unittest.main()
