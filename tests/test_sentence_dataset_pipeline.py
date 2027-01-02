"""Tests for the reproducible sentence-level dataset preparation pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import split_sentences
from src.sentence_dataset_pipeline import (
    DATASET_PIPELINE_VERSION,
    SENTENCE_DATASET_COLUMNS,
    TARGET_CATEGORIES,
    SentenceDatasetConfig,
    align_sentences_between_passages,
    assign_source_groups,
    build_sentence_level_dataset,
    deduplicate_sentence_pairs,
    inspect_existing_datasets,
    map_source_to_category,
    parse_lfs_pointer,
    read_verified_csv,
    split_sentence_dataset_stratified,
    verify_sentence_dataset_leakage,
)


def _make_sample_parent_df() -> pd.DataFrame:
    """Create a small realistic fixture containing all 6 target categories + edge cases."""
    rows: list[dict[str, object]] = []
    # Build 12 distinct source groups per category so 70/15/15 stratified splitting is testable
    for i in range(12):
        topic = f"TopicAlpha{i}"
        # 1. Exact plagiarism (multi-sentence with one exact match and one unrelated tail)
        rows.append(
            {
                "pair_id": f"pan_exact_{i}",
                "group_id": f"pan_g_exact_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "split": "train",
                "label": 1,
                "label_name": "plagiarism",
                "fine_label": "artificial_none",
                "obfuscation": "none",
                "source_doc_id": f"src_exact_{i}.txt",
                "candidate_doc_id": f"susp_exact_{i}.txt",
                "source_offset": 100 * i,
                "suspicious_offset": 200 * i,
                "text_a": (
                    f"{topic} neural networks extract reliable features from large annotated corpora. "
                    f"Unrelated filler sentence number {i} discusses harbour tide charts."
                ),
                "text_b": (
                    f"{topic} neural networks extract reliable features from large annotated corpora. "
                    f"Completely different closing remark {i} mentions mountain weather reports."
                ),
            }
        )
        # 2. Light paraphrasing
        rows.append(
            {
                "pair_id": f"pan_light_{i}",
                "group_id": f"pan_g_light_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "split": "train",
                "label": 1,
                "label_name": "plagiarism",
                "fine_label": "artificial_low",
                "obfuscation": "low",
                "source_doc_id": f"src_light_{i}.txt",
                "candidate_doc_id": f"susp_light_{i}.txt",
                "source_offset": 10,
                "suspicious_offset": 20,
                "text_a": (
                    f"{topic} coastal wetlands absorb storm surge energy and protect nearby urban districts."
                ),
                "text_b": (
                    f"{topic} coastal wetlands soak up storm surge energy and shield nearby urban districts."
                ),
            }
        )
        # 3. Moderate paraphrasing (PAN simulated)
        rows.append(
            {
                "pair_id": f"pan_mod_{i}",
                "group_id": f"pan_g_mod_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "split": "val",
                "label": 1,
                "label_name": "plagiarism",
                "fine_label": "simulated",
                "obfuscation": "not_applicable",
                "source_doc_id": f"src_mod_{i}.txt",
                "candidate_doc_id": f"susp_mod_{i}.txt",
                "source_offset": 30,
                "suspicious_offset": 40,
                "text_a": (
                    f"{topic} central banks raise benchmark lending rates to cool consumer inflation quickly."
                ),
                "text_b": (
                    f"{topic} central monetary banks increase lending interest rates to curb rising inflation rapidly."
                ),
            }
        )
        # 4. Heavy paraphrasing (PAN artificial_high)
        rows.append(
            {
                "pair_id": f"pan_heavy_{i}",
                "group_id": f"pan_g_heavy_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "split": "test",
                "label": 1,
                "label_name": "plagiarism",
                "fine_label": "artificial_high",
                "obfuscation": "high",
                "source_doc_id": f"src_heavy_{i}.txt",
                "candidate_doc_id": f"susp_heavy_{i}.txt",
                "source_offset": 50,
                "suspicious_offset": 60,
                "text_a": (
                    f"{topic} vaccination programs reduce hospital admissions for infectious respiratory illnesses."
                ),
                "text_b": (
                    f"{topic} immunization efforts cut hospital stays caused by contagious respiratory diseases."
                ),
            }
        )
        # 5. Original writing (PAN clean negative)
        rows.append(
            {
                "pair_id": f"pan_neg_{i}",
                "group_id": f"pan_g_neg_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "split": "train",
                "label": 0,
                "label_name": "non_plagiarism",
                "fine_label": "negative_clean_doc",
                "obfuscation": "none",
                "source_doc_id": f"src_neg_{i}.txt",
                "candidate_doc_id": f"susp_neg_{i}.txt",
                "source_offset": 0,
                "suspicious_offset": 0,
                "text_a": (
                    f"{topic} violin makers season spruce soundboards for decades in quiet workshops. "
                    f"Additional carpentry detail {i} describes hand planes and maple scroll carving."
                ),
                "text_b": (
                    f"{topic} glaciologists drill ice cores across polar plateaus to measure ancient air bubbles. "
                    f"Separate geology remark {i} analyzes volcanic ash layers inside sedimentary basins."
                ),
            }
        )
        # 6. Semantically related but independently written (MRPC non-paraphrase)
        rows.append(
            {
                "pair_id": f"mrpc_neg_{i}",
                "group_id": f"mrpc_g_{i}",
                "dataset_source": "mrpc",
                "task_type": "paraphrase_identification",
                "split": "train",
                "label": 0,
                "label_name": "non_paraphrase",
                "fine_label": "mrpc_non_paraphrase",
                "obfuscation": "newswire_edit",
                "source_doc_id": f"mrpc_s_{i}_a",
                "candidate_doc_id": f"mrpc_s_{i}_b",
                "source_offset": np.nan,
                "suspicious_offset": np.nan,
                "text_a": f"{topic} quarterly earnings rose by four percent during the final fiscal period.",
                "text_b": f"{topic} executives announced plans to open two regional distribution centers next spring.",
            }
        )

    # Ambiguous Webis rejected paraphrase -> MUST be excluded, NOT labeled
    rows.append(
        {
            "pair_id": "webis_rej_0",
            "group_id": "webis_g_0",
            "dataset_source": "webis_cpc_11",
            "task_type": "paraphrase_identification",
            "split": "train",
            "label": 0,
            "label_name": "non_paraphrase",
            "fine_label": "rejected_paraphrase",
            "obfuscation": "crowdsourced",
            "source_doc_id": "webis_hit_0",
            "candidate_doc_id": "webis_pair_0",
            "source_offset": np.nan,
            "suspicious_offset": np.nan,
            "text_a": "Original paragraph about urban transportation corridors and commuter demand.",
            "text_b": "Original paragraph about urban transportation corridors and commuter demand.",
        }
    )

    # Exact duplicate of pan_light_0 -> MUST be deduplicated
    dup_row = dict(rows[1])
    dup_row["pair_id"] = "pan_light_0_dup"
    rows.append(dup_row)

    # Reversed symmetric duplicate of mrpc_neg_0 -> MUST be deduplicated
    sym_row = dict(rows[5])
    sym_row["pair_id"] = "mrpc_neg_0_sym"
    sym_row["text_a"], sym_row["text_b"] = sym_row["text_b"], sym_row["text_a"]
    rows.append(sym_row)

    return pd.DataFrame(rows)


class TestSentenceDatasetPipeline(unittest.TestCase):
    """Unit and end-to-end checks for sentence-level preparation invariants."""

    def test_lfs_pointer_detection_and_safe_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / "plagiarism_train.csv"
            pointer.write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:0d5aa0a8bc2b50b22907a870b93ddfac189b588b102c617ebba17bb2ce095a65\n"
                "size 134511468\n",
                encoding="utf-8",
            )
            info = parse_lfs_pointer(pointer)
            self.assertIsNotNone(info)
            assert info is not None
            self.assertEqual(info["expected_bytes"], 134511468)
            with self.assertRaisesRegex(FileNotFoundError, "git lfs pull"):
                read_verified_csv(pointer)

            # Inspecting real workspace detects unresolved LFS pointers accurately
            real_inspection = inspect_existing_datasets("datasets")
            self.assertGreater(real_inspection["summary"]["lfs_pointers"], 0)

    def test_labeling_methodology_never_mislables_paraphrases_as_plagiarism(self) -> None:
        m_exact = map_source_to_category("pan_pc_11", 1, "artificial_none")
        self.assertEqual(m_exact["category"], "exact_plagiarism")
        self.assertEqual(m_exact["is_plagiarism"], 1)

        m_light = map_source_to_category("pan_pc_11", 1, "artificial_low")
        self.assertEqual(m_light["category"], "light_paraphrasing")

        m_mod = map_source_to_category("pan_pc_11", 1, "simulated")
        self.assertEqual(m_mod["category"], "moderate_paraphrasing")
        self.assertTrue(m_mod["review_required"])

        m_heavy = map_source_to_category("pan_pc_11", 1, "artificial_high")
        self.assertEqual(m_heavy["category"], "heavy_paraphrasing")

        m_orig = map_source_to_category("pan_pc_11", 0, "negative_clean_doc")
        self.assertEqual(m_orig["category"], "original_writing")
        self.assertEqual(m_orig["is_plagiarism"], 0)

        m_rel = map_source_to_category("mrpc", 0, "mrpc_non_paraphrase")
        self.assertEqual(m_rel["category"], "semantically_related_independent")
        self.assertEqual(m_rel["is_plagiarism"], 0)

        # MRPC accepted paraphrase excluded by default; if enabled, NEVER marked plagiarism
        self.assertIsNone(map_source_to_category("mrpc", 1, "mrpc_paraphrase")["category"])
        m_para_opt = map_source_to_category(
            "mrpc", 1, "mrpc_paraphrase", include_paraphrase_corpora=True
        )
        self.assertEqual(m_para_opt["category"], "moderate_paraphrasing")
        self.assertEqual(m_para_opt["is_plagiarism"], 0)

        # Webis rejected attempt is ambiguous -> always excluded
        m_webis_rej = map_source_to_category(
            "webis_cpc_11", 0, "rejected_paraphrase",
            include_paraphrase_corpora=True, include_webis_accepted=True,
        )
        self.assertIsNone(m_webis_rej["category"])
        self.assertEqual(m_webis_rej["exclusion_reason"], "ambiguous_rejected_paraphrase")

    def test_alignment_drops_unaligned_and_keeps_exact_sentence_matches(self) -> None:
        cfg = SentenceDatasetConfig(min_chars=20, min_words=4)
        text_a = (
            "Exact copied sentence shared across both documents reliably. "
            "Harbour tide schedules vary significantly with lunar cycles."
        )
        text_b = (
            "Exact copied sentence shared across both documents reliably. "
            "Volcanic crater lakes exhibit acidic mineral compositions."
        )
        kept, dropped = align_sentences_between_passages(
            text_a, text_b, category="exact_plagiarism", config=cfg
        )
        self.assertEqual(len(kept), 1)
        self.assertGreaterEqual(dropped, 1)
        self.assertEqual(kept[0]["alignment_method"], "exact_normalized_match")
        self.assertEqual(kept[0]["alignment_score"], 1.0)

        # Completely unrelated multi-sentence texts marked exact_plagiarism yield 0 pairs (not forced!)
        kept_none, _ = align_sentences_between_passages(
            "Bakers knead sourdough starters overnight in humid rooms. Wheat flour varies by protein.",
            "Astronomers observe distant neutron stars with radio dishes. Pulsars emit periodic signals.",
            category="exact_plagiarism",
            config=cfg,
        )
        self.assertEqual(kept_none, [])

    def test_deduplication_and_conflict_removal(self) -> None:
        df = pd.DataFrame(
            [
                {"text_a_norm": "Alpha sentence one.", "text_b_norm": "Beta sentence two.", "category": "light_paraphrasing"},
                {"text_a_norm": "Alpha sentence one.", "text_b_norm": "Beta sentence two.", "category": "light_paraphrasing"},
                {"text_a_norm": "Beta sentence two.", "text_b_norm": "Alpha sentence one.", "category": "light_paraphrasing"},
                {"text_a_norm": "Gamma sentence three.", "text_b_norm": "Delta sentence four.", "category": "exact_plagiarism"},
                {"text_a_norm": "Delta sentence four.", "text_b_norm": "Gamma sentence three.", "category": "original_writing"},
            ]
        )
        dedup, audit = deduplicate_sentence_pairs(df)
        self.assertEqual(audit["conflicting_label_rows_removed"], 2)
        self.assertEqual(audit["exact_duplicates_removed"], 1)
        self.assertEqual(audit["symmetric_duplicates_removed"], 1)
        self.assertEqual(len(dedup), 1)

    def test_end_to_end_build_splits_leakage_and_artifacts(self) -> None:
        parent_df = _make_sample_parent_df()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sentence_level"
            cfg = SentenceDatasetConfig(
                datasets_dir=str(Path(tmp) / "datasets"),
                output_dir=str(out_dir),
                random_state=42,
            )
            res = build_sentence_level_dataset(
                cfg, source_df=parent_df, write_outputs=True
            )

            data = res["data"]
            self.assertEqual(list(data.columns), SENTENCE_DATASET_COLUMNS)
            self.assertEqual(set(data["category"].unique()), set(TARGET_CATEGORIES))
            self.assertEqual(set(data["split"].unique()), {"train", "val", "test"})
            self.assertEqual(res["stats"]["dataset_version"], DATASET_PIPELINE_VERSION)

            # Ambiguous Webis row recorded in excluded table, never in output
            self.assertNotIn("webis_rej_0", set(data["parent_pair_id"]))
            self.assertIn("webis_rej_0", set(res["excluded"]["parent_pair_id"]))

            # Deduplication removed both exact and symmetric duplicates
            self.assertGreaterEqual(res["stats"]["dedup_audit"]["exact_duplicates_removed"], 1)
            self.assertGreaterEqual(res["stats"]["dedup_audit"]["symmetric_duplicates_removed"], 1)

            # Zero cross-split leakage across ALL 8 checks
            leak = res["leakage_report"]
            self.assertEqual(leak["total_leakage_violations"], 0, leak)

            # Every extracted row is truly sentence-level (matches app prediction unit!)
            for text_a, text_b in zip(data["text_a"], data["text_b"]):
                self.assertEqual(len(split_sentences(str(text_a))), 1)
                self.assertEqual(len(split_sentences(str(text_b))), 1)

            # Every expected artifact written cleanly
            for fname in (
                "sentence_train.csv",
                "sentence_val.csv",
                "sentence_test.csv",
                "sentence_excluded_review.csv",
                "sentence_class_distribution.csv",
                "sentence_leakage_report.json",
                "sentence_dataset_stats.json",
            ):
                self.assertTrue((out_dir / fname).exists(), fname)

            stats_disk = json.loads((out_dir / "sentence_dataset_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats_disk["leakage_checks"]["total_leakage_violations"], 0)

    def test_protected_output_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "datasets"
            for protected in ("processed", "test", "raw"):
                cfg = SentenceDatasetConfig(
                    datasets_dir=str(ds_dir),
                    output_dir=str(ds_dir / protected),
                )
                with self.assertRaisesRegex(ValueError, "protected directory"):
                    build_sentence_level_dataset(
                        cfg, source_df=_make_sample_parent_df(), write_outputs=False
                    )


if __name__ == "__main__":
    unittest.main()
