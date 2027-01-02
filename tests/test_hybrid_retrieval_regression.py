"""Regression tests for hybrid LSH + lexical candidate retrieval."""

from unittest.mock import patch
import unittest

from src.integration import _candidate_ids


class TestHybridCandidateRetrieval(unittest.TestCase):
    def test_lexical_shortlist_is_added_when_lsh_has_partial_hits(self) -> None:
        query = (
            "A neural network learns useful representations from training examples "
            "by adjusting its weights through repeated optimization."
        )
        passages = {
            "missed_true_match": query,
            "lsh_unrelated_hit": (
                "Astronomers measure the brightness of distant stars using telescopes."
            ),
        }
        passages.update(
            {
                f"filler_{index:03d}": (
                    f"Unrelated filler passage number {index} discusses ordinary topics."
                )
                for index in range(205)
            }
        )

        # Simulate the failure mode: LSH returns a hit, but it misses the true match.
        with patch(
            "src.integration.retrieve_candidates",
            return_value=[
                {
                    "doc_id": "lsh_unrelated_hit",
                    "estimated_jaccard": 0.22,
                    "exact_jaccard": 0.0,
                }
            ],
        ):
            candidates, lsh_hit_count = _candidate_ids(
                query, passages, lsh_index=object()
            )

        candidate_ids = [item["passage_id"] for item in candidates]
        self.assertEqual(lsh_hit_count, 1)
        self.assertIn("missed_true_match", candidate_ids)
        self.assertLessEqual(len(candidate_ids), 40)

    def test_small_reference_library_keeps_exhaustive_candidate_behavior(self) -> None:
        query = "A short sentence about data mining."
        passages = {
            "source_a": query,
            "source_b": "A different sentence about ocean currents.",
        }
        with patch("src.integration.retrieve_candidates", return_value=[]):
            candidates, lsh_hit_count = _candidate_ids(
                query, passages, lsh_index=object()
            )

        self.assertEqual(lsh_hit_count, 0)
        self.assertEqual(
            {item["passage_id"] for item in candidates},
            set(passages),
        )


if __name__ == "__main__":
    unittest.main()
