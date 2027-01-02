"""Unit and data-integrity tests for the hard-negative pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.hard_negative_pipeline import (
    HARD_NEGATIVE_COLUMNS,
    HARD_NEGATIVE_TYPES,
    POSITIVE_TYPES,
    HardNegativeConfig,
    assign_and_split_hard_negative_dataset,
    build_hard_negatives_from_real_datasets,
    ensure_safe_output_dir,
    extract_mrpc_hard_negatives,
    mine_hard_negatives_from_verified_pool,
    validate_hard_negative_pair,
)


class TestHardNegativeValidation(unittest.TestCase):
    """Ensure anti-contamination rules reject false negatives and short spam."""

    def test_rejects_exact_and_near_duplicate_contamination(self) -> None:
        cfg = HardNegativeConfig(
            max_word_ngram_for_negative=0.55,
            max_tfidf_for_negative=0.72,
            reject_exact_match_span_words=8,
        )
        same = "Deep neural networks extract hierarchical patterns from large labeled datasets."
        self.assertFalse(
            validate_hard_negative_pair(
                same, same, word_ngram_similarity=1.0, tfidf_cosine_similarity=1.0, config=cfg
            )["valid"]
        )
        # Shared 8-word contiguous span -> rejected as contamination
        span_a = "The committee decided to postpone the annual regional symposium until autumn."
        span_b = "Yesterday the committee decided to postpone the annual regional symposium because of storms."
        res_span = validate_hard_negative_pair(
            span_a, span_b, word_ngram_similarity=0.35, tfidf_cosine_similarity=0.45, config=cfg
        )
        self.assertFalse(res_span["valid"])
        self.assertEqual(res_span["reason"], "long_exact_span_contamination")

        # High word n-gram overlap -> rejected
        res_wng = validate_hard_negative_pair(
            "Coastal ecosystems protect shorelines against severe tropical storms regularly.",
            "Coastal ecosystems shield shorelines against severe tropical storms annually.",
            word_ngram_similarity=0.60,
            tfidf_cosine_similarity=0.50,
            config=cfg,
        )
        self.assertFalse(res_wng["valid"])
        self.assertEqual(res_wng["reason"], "word_ngram_near_duplicate_contamination")

        # High TF-IDF overlap -> rejected
        res_tf = validate_hard_negative_pair(
            "One independent sentence discussing astronomy and dark matter.",
            "Another independent sentence discussing physics and galaxies.",
            word_ngram_similarity=0.10,
            tfidf_cosine_similarity=0.80,
            config=cfg,
        )
        self.assertFalse(res_tf["valid"])
        self.assertEqual(res_tf["reason"], "tfidf_near_duplicate_contamination")

        # Clean hard negative -> accepted
        res_ok = validate_hard_negative_pair(
            "Ethics boards audit neural networks for legal fairness and accountability.",
            "Neural networks use convolutional layers to detect edges inside photographs.",
            word_ngram_similarity=0.12,
            tfidf_cosine_similarity=0.28,
            sbert_similarity=0.58,
            config=cfg,
        )
        self.assertTrue(res_ok["valid"])
        self.assertTrue(res_ok["meets_hard_band"])

    def test_rejects_short_and_empty_inputs(self) -> None:
        self.assertFalse(
            validate_hard_negative_pair(
                "", "Valid academic sentence for testing.",
                word_ngram_similarity=0.0, tfidf_cosine_similarity=0.0,
            )["valid"]
        )
        self.assertFalse(
            validate_hard_negative_pair(
                "Too short", "Another valid academic sentence for testing.",
                word_ngram_similarity=0.0, tfidf_cosine_similarity=0.0,
            )["valid"]
        )


class TestHardNegativeExtractionAndMining(unittest.TestCase):
    """Verify MRPC extraction, verified-pool mining, and leak-free splitting."""

    def test_extract_mrpc_hard_negatives_filters_contaminated_and_preserves_provenance(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "pair_id": "mrpc_0",
                    "group_id": "g0",
                    "dataset_source": "mrpc",
                    "label": 0,
                    "fine_label": "mrpc_non_paraphrase",
                    "source_doc_id": "m_a0",
                    "candidate_doc_id": "m_b0",
                    "text_a": "Regulators opened a formal inquiry into telecommunications pricing practices nationwide.",
                    "text_b": "Shares of major wireless carriers fluctuated after quarterly subscriber forecasts dropped.",
                },
                {
                    "pair_id": "mrpc_1_pos_ignored",
                    "group_id": "g1",
                    "dataset_source": "mrpc",
                    "label": 1,
                    "fine_label": "mrpc_paraphrase",
                    "source_doc_id": "m_a1",
                    "candidate_doc_id": "m_b1",
                    "text_a": "The company reported higher profits during the third quarter.",
                    "text_b": "The firm announced increased earnings for the third quarter.",
                },
                {
                    "pair_id": "mrpc_2_contaminated",
                    "group_id": "g2",
                    "dataset_source": "mrpc",
                    "label": 0,
                    "fine_label": "mrpc_non_paraphrase",
                    "source_doc_id": "m_a2",
                    "candidate_doc_id": "m_b2",
                    "text_a": "The research institute published its comprehensive annual climate assessment report yesterday.",
                    "text_b": "The research institute published its comprehensive annual climate assessment report yesterday.",
                },
            ]
        )
        accepted, rejected = extract_mrpc_hard_negatives(df)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(accepted.iloc[0]["parent_pair_id"], "mrpc_0")
        self.assertEqual(accepted.iloc[0]["label_origin"], "direct_human_annotation_mrpc")
        self.assertEqual(int(accepted.iloc[0]["is_plagiarism"]), 0)
        self.assertFalse(bool(accepted.iloc[0]["review_required"]))

    def test_mining_respects_pools_excludes_forbidden_pairs_and_flags_review(self) -> None:
        pool_items = [
            {
                "doc_id": "d1",
                "pool_id": "train",
                "text": "Neural networks use gradient descent optimization to update synaptic parameters during supervised training.",
            },
            {
                "doc_id": "d2",
                "pool_id": "train",
                "text": "Governance audits evaluate neural networks and supervised training records for legal transparency.",
            },
            # Different pool -> MUST NEVER be paired with d1/d2
            {
                "doc_id": "d3",
                "pool_id": "test",
                "text": "Neural networks require careful hyperparameter tuning during supervised training experiments.",
            },
            # Forbidden doc pair with d1
            {
                "doc_id": "d4",
                "pool_id": "train",
                "text": "Convolutional neural networks extract spatial features from training imagery effectively.",
            },
        ]
        acc, _ = mine_hard_negatives_from_verified_pool(
            pool_items,
            config=HardNegativeConfig(min_tfidf_for_mined_hard_neg=0.10),
            excluded_doc_pairs={("d1", "d4")},
        )
        self.assertGreaterEqual(len(acc), 1)
        # Ensure pool isolation and forbidden pair exclusion
        for row in acc.itertuples(index=False):
            self.assertNotEqual({row.source_doc_id, row.candidate_doc_id}, {"d1", "d4"})
            self.assertNotIn("d3", {row.source_doc_id, row.candidate_doc_id})
            self.assertTrue(bool(row.review_required))
            self.assertEqual(row.label_origin, "mined_from_verified_non_plagiarized_pool")

    def test_split_and_zero_leakage_across_all_subtypes(self) -> None:
        rows = []
        all_subtypes = list(HARD_NEGATIVE_TYPES) + list(POSITIVE_TYPES)
        for st in all_subtypes:
            is_pos = st in POSITIVE_TYPES
            for i in range(10):
                rows.append(
                    {
                        "pair_id": f"{st}_{i}",
                        "parent_pair_id": f"p_{st}_{i}",
                        "parent_group_id": f"pg_{st}_{i}",
                        "dataset_source": "fixture",
                        "original_label": int(is_pos),
                        "original_fine_label": st,
                        "label": int(is_pos),
                        "label_name": "plagiarism" if is_pos else "non_plagiarism",
                        "is_plagiarism": int(is_pos),
                        "sample_role": "positive" if is_pos else "hard_negative",
                        "subtype": st,
                        "label_origin": "test_fixture",
                        "review_required": False,
                        "text_a": f"Unique source sentence {st} index {i} discussing domain theory.",
                        "text_b": f"Unique candidate sentence {st} index {i} expressing test ideas.",
                        "text_a_norm": f"Unique source sentence {st} index {i} discussing domain theory.",
                        "text_b_norm": f"Unique candidate sentence {st} index {i} expressing test ideas.",
                        "source_doc_id": f"src_{st}_{i}",
                        "candidate_doc_id": f"cand_{st}_{i}",
                        "word_ngram_similarity": 0.15,
                        "tfidf_cosine_similarity": 0.25,
                        "sbert_similarity": 0.50,
                        "exact_match_indicator": 0.0,
                        "validation_status": "accepted",
                        "rejection_reason": None,
                        "group_id": "",
                        "split": "",
                        "pipeline_version": "1.0.0",
                    }
                )
        df_split, leakage = assign_and_split_hard_negative_dataset(
            pd.DataFrame(rows, columns=HARD_NEGATIVE_COLUMNS),
            config=HardNegativeConfig(random_state=42),
        )
        self.assertEqual(leakage["total_leakage_violations"], 0, leakage)
        self.assertEqual(set(df_split["split"].unique()), {"train", "val", "test"})
        self.assertEqual(len(df_split), len(rows))

    def test_protected_output_guards_and_lfs_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "datasets"
            for protected in ("processed", "test", "raw"):
                with self.assertRaisesRegex(ValueError, "protected directory"):
                    ensure_safe_output_dir(ds / protected, datasets_dir=ds)
        with self.assertRaisesRegex(ValueError, "protected directory"):
            ensure_safe_output_dir("models")

        # Real workspace holds LFS pointers -> fails cleanly without writing anything
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "git lfs pull"):
                build_hard_negatives_from_real_datasets(
                    datasets_dir="datasets",
                    output_dir=Path(tmp) / "hard_negatives",
                )


if __name__ == "__main__":
    unittest.main()
