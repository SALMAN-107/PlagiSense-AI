"""Unit and data-integrity tests for Module 1 (src/dataset_pipeline.py)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dataset_pipeline import (
    STANDARD_PAIR_COLUMNS,
    assign_connected_component_groups,
    clean_pair_dataframe,
    enforce_standard_schema,
    normalize_text,
    resolve_project_root,
    split_by_group_stratified,
    verify_no_leakage,
)


class TestDatasetPipelineUnit(unittest.TestCase):
    """Unit tests for text normalization, cleaning, grouping, and leak-free splitting."""

    def test_normalize_text_preserves_words_and_cleans_unicode(self) -> None:
        raw = "“Hello\u00a0world”—it’s\n\ta\x00test…"
        norm = normalize_text(raw)
        self.assertEqual(norm, '"Hello world"-it\'s a test...')

    def test_clean_pair_dataframe_preserves_original_and_removes_invalid_and_dups(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "pair_id": "p1",
                    "dataset_source": "webis_cpc_11",
                    "task_type": "paraphrase_identification",
                    "label": 1,
                    "label_name": "paraphrase",
                    "fine_label": "accepted_paraphrase",
                    "text_a": "Original   sentence with sufficient length here.",
                    "text_b": "Paraphrased sentence with sufficient length here.",
                    "source_doc_id": "s1",
                    "candidate_doc_id": "c1",
                },
                {
                    "pair_id": "p2_dup",
                    "dataset_source": "webis_cpc_11",
                    "task_type": "paraphrase_identification",
                    "label": 1,
                    "label_name": "paraphrase",
                    "fine_label": "accepted_paraphrase",
                    "text_a": "Original sentence with sufficient length here.",
                    "text_b": "Paraphrased sentence with sufficient length here.",
                    "source_doc_id": "s2",
                    "candidate_doc_id": "c2",
                },
                {
                    "pair_id": "p3_short",
                    "dataset_source": "webis_cpc_11",
                    "task_type": "paraphrase_identification",
                    "label": 0,
                    "label_name": "non_paraphrase",
                    "fine_label": "rejected_paraphrase",
                    "text_a": "Valid source sentence with enough words.",
                    "text_b": "yes",
                    "source_doc_id": "s3",
                    "candidate_doc_id": "c3",
                },
                {
                    "pair_id": "p4_missing",
                    "dataset_source": "webis_cpc_11",
                    "task_type": "paraphrase_identification",
                    "label": 0,
                    "label_name": "non_paraphrase",
                    "fine_label": "rejected_paraphrase",
                    "text_a": None,
                    "text_b": "Some text here with enough words.",
                    "source_doc_id": "s4",
                    "candidate_doc_id": "c4",
                },
            ]
        )

        cleaned, audit = clean_pair_dataframe(df, min_chars=20, min_words=3)
        self.assertEqual(audit["raw_rows"], 4)
        self.assertEqual(audit["missing_value_rows_removed"], 1)
        self.assertEqual(audit["invalid_short_rows_removed"], 1)
        self.assertEqual(audit["exact_duplicate_rows_removed"], 1)
        self.assertEqual(audit["final_clean_rows"], 1)
        # Original spacing is preserved verbatim in text_a
        self.assertEqual(cleaned.iloc[0]["text_a"], "Original   sentence with sufficient length here.")
        self.assertEqual(cleaned.iloc[0]["text_a_norm"], "Original sentence with sufficient length here.")

    def test_connected_component_splitting_prevents_leakage(self) -> None:
        rows = []
        # Create 20 independent pairs + 4 pairs sharing sentence/doc IDs
        for i in range(20):
            rows.append(
                {
                    "pair_id": f"r_{i}",
                    "label": i % 2,
                    "text_a_norm": f"Unique source sentence number {i} for testing.",
                    "text_b_norm": f"Unique candidate sentence number {i} for testing.",
                    "source_doc_id": f"src_{i}",
                    "candidate_doc_id": f"cand_{i}",
                }
            )
        # Shared chain across src_shared_0 -> cand_shared_0 -> src_shared_1
        rows.append(
            {
                "pair_id": "chain_1",
                "label": 1,
                "text_a_norm": "Shared sentence alpha in cluster.",
                "text_b_norm": "Shared sentence beta in cluster.",
                "source_doc_id": "src_shared_A",
                "candidate_doc_id": "cand_shared_B",
            }
        )
        rows.append(
            {
                "pair_id": "chain_2",
                "label": 0,
                "text_a_norm": "Shared sentence beta in cluster.",
                "text_b_norm": "Shared sentence gamma in cluster.",
                "source_doc_id": "cand_shared_B",
                "candidate_doc_id": "cand_shared_C",
            }
        )
        df = pd.DataFrame(rows)
        grouped = assign_connected_component_groups(df, "test")
        split_df = split_by_group_stratified(grouped, 0.70, 0.15, 0.15, random_state=42)
        leak = verify_no_leakage(split_df)
        for k, v in leak.items():
            self.assertEqual(v, 0, f"Leakage detected for {k}: {v}")
        # Both chain rows must share the same group_id and split
        chain_splits = split_df[split_df["pair_id"].str.startswith("chain_")]["split"].nunique()
        self.assertEqual(chain_splits, 1)


class TestGeneratedArtifactsIntegrity(unittest.TestCase):
    """Integration checks on generated Module 1 datasets (skipped until outputs exist)."""

    def test_processed_and_test_outputs_integrity(self) -> None:
        root = resolve_project_root()
        proc = root / "datasets" / "processed"
        test_dir = root / "datasets" / "test"
        required_proc = [
            "plagiarism_train.csv",
            "plagiarism_val.csv",
            "paraphrase_train.csv",
            "paraphrase_val.csv",
        ]
        required_test = [
            "plagiarism_test.csv",
            "paraphrase_test.csv",
            "mrpc_test.csv",
            "webis_cpc11_test.csv",
        ]
        if not all((proc / f).exists() for f in required_proc):
            self.skipTest("Processed datasets have not been generated yet.")

        plag_all = pd.concat(
            [
                pd.read_csv(proc / "plagiarism_train.csv"),
                pd.read_csv(proc / "plagiarism_val.csv"),
                pd.read_csv(test_dir / "plagiarism_test.csv"),
            ],
            ignore_index=True,
        )
        para_all = pd.concat(
            [
                pd.read_csv(proc / "paraphrase_train.csv"),
                pd.read_csv(proc / "paraphrase_val.csv"),
                pd.read_csv(test_dir / "paraphrase_test.csv"),
            ],
            ignore_index=True,
        )

        # Schema & task separation invariants
        self.assertEqual(list(plag_all.columns), STANDARD_PAIR_COLUMNS)
        self.assertEqual(list(para_all.columns), STANDARD_PAIR_COLUMNS)
        self.assertEqual(set(plag_all["task_type"].unique()), {"plagiarism_detection"})
        self.assertEqual(set(plag_all["dataset_source"].unique()), {"pan_pc_11"})
        self.assertEqual(set(para_all["task_type"].unique()), {"paraphrase_identification"})
        self.assertTrue(set(para_all["dataset_source"].unique()).issubset({"mrpc", "webis_cpc_11"}))

        # No missing values in essential columns
        for df in (plag_all, para_all):
            for col in ["pair_id", "text_a", "text_b", "text_a_norm", "text_b_norm", "label", "group_id", "split"]:
                self.assertEqual(int(df[col].isna().sum()), 0, f"Nulls found in {col}")

        # Zero cross-split leakage
        for name, df in [("plagiarism", plag_all), ("paraphrase", para_all)]:
            leak = verify_no_leakage(df)
            for k, v in leak.items():
                self.assertEqual(v, 0, f"{name} leakage in {k}: {v}")


if __name__ == "__main__":
    unittest.main()
