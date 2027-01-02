"""Regression tests verifying the fixes for all three negative-data weaknesses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.classifier import find_optimal_threshold
from src.dataset_pipeline import (
    STANDARD_PAIR_COLUMNS,
    build_pan_plagiarism_pairs,
    build_plagiarism_training_with_mrpc_hard_negatives,
    filter_unreliable_webis_rejected,
    verify_no_leakage,
)


class TestPanHardNegativeMiningFix(unittest.TestCase):
    """Weakness #1 fix: PAN-PC-11 mines in-pool lexical hard negatives instead of random-only."""

    def test_build_pan_pairs_creates_guarded_hard_negatives_without_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 12 source docs + 12 suspicious docs (6 plagiarized, 6 clean)
            doc_rows = []
            ann_rows = []
            shared_terms = (
                "neural optimization gradient tensor convergence accuracy validation "
                "dataset regularization backpropagation epoch batch momentum"
            )
            for i in range(6):
                src_p = root / f"src_pos_{i}.txt"
                susp_p = root / f"susp_pos_{i}.txt"
                copied = (
                    f"Exact copied research finding number {i} demonstrating stable model behavior "
                    f"across multi-domain benchmark evaluations under controlled conditions."
                )
                src_p.write_text(f"Introductory paragraph {i} " + ("alpha " * 40) + copied + (" omega " * 40), encoding="utf-8")
                susp_p.write_text(f"Student essay header {i} " + ("beta " * 40) + copied + (" gamma " * 40), encoding="utf-8")
                doc_rows.append({"doc_id": src_p.name, "role": "source", "has_txt": True, "txt_path": str(src_p), "file_bytes": 2000, "lang": "en", "num_plagiarism_features": 0})
                doc_rows.append({"doc_id": susp_p.name, "role": "suspicious", "has_txt": True, "txt_path": str(susp_p), "file_bytes": 2000, "lang": "en", "num_plagiarism_features": 1})
                stxt = src_p.read_text(encoding="utf-8")
                utxt = susp_p.read_text(encoding="utf-8")
                ann_rows.append({
                    "annotation_id": f"a_{i}",
                    "suspicious_doc_id": susp_p.name,
                    "source_doc_id": src_p.name,
                    "source_file_exists": True,
                    "type": "artificial",
                    "obfuscation": "none",
                    "this_language": "en",
                    "source_language": "en",
                    "this_offset": utxt.index(copied),
                    "this_length": len(copied),
                    "source_offset": stxt.index(copied),
                    "source_length": len(copied),
                })

            # Clean source + clean suspicious docs sharing terminology WITHOUT copying
            for i in range(12):
                src_c = root / f"src_clean_{i}.txt"
                susp_c = root / f"susp_clean_{i}.txt"
                src_c.write_text(
                    f"Independent laboratory memo {i} examines {shared_terms} "
                    f"alongside varied statistical notes {i * 7} " + (f"term{i} " * 45),
                    encoding="utf-8",
                )
                susp_c.write_text(
                    f"Original seminar discussion {i} reviews {shared_terms} "
                    f"using distinct field observations {i * 13} " + (f"word{i} " * 45),
                    encoding="utf-8",
                )
                doc_rows.append({"doc_id": src_c.name, "role": "source", "has_txt": True, "txt_path": str(src_c), "file_bytes": 2000, "lang": "en", "num_plagiarism_features": 0})
                doc_rows.append({"doc_id": susp_c.name, "role": "suspicious", "has_txt": True, "txt_path": str(susp_c), "file_bytes": 2000, "lang": "en", "num_plagiarism_features": 0})

            mono_df, _ = build_pan_plagiarism_pairs(
                pd.DataFrame(doc_rows),
                pd.DataFrame(ann_rows),
                neg_to_pos_ratio=1.0,
                hard_negative_ratio=0.5,
                min_hard_neg_tfidf=0.10,
                random_state=42,
            )
            negs = mono_df[mono_df["label"] == 0]
            self.assertEqual(len(negs), 6)
            hard_negs = negs[negs["fine_label"] == "negative_hard_lexical"]
            self.assertGreaterEqual(len(hard_negs), 1)
            for row in hard_negs.itertuples(index=False):
                meta = json.loads(row.metadata_json)
                self.assertEqual(meta["sampling_strategy"], "negative_hard_lexical")
                self.assertTrue(meta["review_required"])
                self.assertLess(meta["word_ngram_similarity"], 0.55)
                self.assertLess(meta["tfidf_cosine_similarity"], 0.72)

            # Backward compatibility: hard_negative_ratio=0.0 produces legacy random-only negatives
            legacy_df, _ = build_pan_plagiarism_pairs(
                pd.DataFrame(doc_rows),
                pd.DataFrame(ann_rows),
                neg_to_pos_ratio=1.0,
                hard_negative_ratio=0.0,
                random_state=42,
            )
            self.assertFalse((legacy_df["fine_label"] == "negative_hard_lexical").any())

            with self.assertRaises(ValueError):
                build_pan_plagiarism_pairs(
                    pd.DataFrame(doc_rows), pd.DataFrame(ann_rows), hard_negative_ratio=1.5
                )


class TestWebisRejectedQuarantineFix(unittest.TestCase):
    """Weakness #2 fix: Quarantines spam and near-verbatim failed MTurk rejected attempts."""

    def test_quarantines_spam_and_near_verbatim_and_marks_unreliable(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "pair_id": "w_acc",
                    "label": 1,
                    "fine_label": "accepted_paraphrase",
                    "text_a": "Urban transit investments shorten commuter delays across growing metropolitan regions.",
                    "text_b": "Expanding public transportation reduces travel times inside busy city areas.",
                },
                {
                    "pair_id": "w_spam_short",
                    "label": 0,
                    "fine_label": "rejected_paraphrase",
                    "text_a": "Urban transit investments shorten commuter delays across growing metropolitan regions.",
                    "text_b": "yes ok",
                },
                {
                    "pair_id": "w_spam_rep",
                    "label": 0,
                    "fine_label": "rejected_paraphrase",
                    "text_a": "Urban transit investments shorten commuter delays across growing metropolitan regions.",
                    "text_b": "blah blah blah blah blah blah blah blah",
                },
                {
                    "pair_id": "w_near_verbatim",
                    "label": 0,
                    "fine_label": "rejected_paraphrase",
                    "text_a": "Urban transit investments shorten commuter delays across growing metropolitan regions.",
                    "text_b": "Urban transit investments shorten commuter delays across major metropolitan regions.",
                },
                {
                    "pair_id": "w_low_overlap",
                    "label": 0,
                    "fine_label": "rejected_paraphrase",
                    "text_a": "Urban transit investments shorten commuter delays across growing metropolitan regions.",
                    "text_b": "Volcanologists record sulfur dioxide plumes above dormant calderas using optical instruments.",
                },
            ]
        )
        kept, quarantined, audit = filter_unreliable_webis_rejected(df)
        self.assertEqual(audit["accepted_paraphrases_kept"], 1)
        self.assertEqual(audit["rejected_low_overlap_kept"], 1)
        self.assertEqual(audit["quarantined_spam_or_short"], 2)
        self.assertEqual(audit["quarantined_near_verbatim"], 1)
        self.assertEqual(set(quarantined["pair_id"]), {"w_spam_short", "w_spam_rep", "w_near_verbatim"})
        self.assertEqual(set(kept["pair_id"]), {"w_acc", "w_low_overlap"})
        # Crucial safety flag: NO Webis row is marked reliable for plagiarism negatives
        self.assertFalse(kept["reliable_for_plagiarism_negative"].any())
        self.assertFalse(quarantined["reliable_for_plagiarism_negative"].any())


class TestMrpcHardNegativeIntegrationFix(unittest.TestCase):
    """Weakness #3 fix: Safely integrates validated MRPC non-paraphrases into plagiarism splits."""

    def test_merges_mrpc_hard_negatives_with_zero_leakage(self) -> None:
        pan_rows = []
        for i in range(12):
            pan_rows.append({
                "pair_id": f"pan_{i}",
                "dataset_source": "pan_pc_11",
                "task_type": "plagiarism_detection",
                "label": i % 2,
                "label_name": "plagiarism" if i % 2 else "non_plagiarism",
                "fine_label": "artificial_low" if i % 2 else "negative_clean_doc",
                "text_a": f"PAN source passage {i} explaining marine acoustics and sonar calibration.",
                "text_b": f"PAN candidate passage {i} discussing underwater propagation measurements.",
                "text_a_norm": f"PAN source passage {i} explaining marine acoustics and sonar calibration.",
                "text_b_norm": f"PAN candidate passage {i} discussing underwater propagation measurements.",
                "source_doc_id": f"psrc_{i}",
                "candidate_doc_id": f"pcand_{i}",
                "group_id": f"pg_{i}",
                "split": "train" if i < 8 else ("val" if i < 10 else "test"),
                "len_a_chars": 70,
                "len_b_chars": 70,
                "len_a_words": 10,
                "len_b_words": 10,
                "length_ratio": 1.0,
            })

        mrpc_rows = []
        for i in range(8):
            mrpc_rows.append({
                "pair_id": f"mrpc_neg_{i}",
                "group_id": f"mg_{i}",
                "dataset_source": "mrpc",
                "label": 0,
                "fine_label": "mrpc_non_paraphrase",
                "source_doc_id": f"ms_a_{i}",
                "candidate_doc_id": f"ms_b_{i}",
                "text_a": f"Company report {i} noted quarterly revenue declined following export disruptions.",
                "text_b": f"Board directors in memo {i} approved renovating three regional warehouses next spring.",
            })
        # Positive MRPC paraphrase -> MUST NEVER be added as plagiarism!
        mrpc_rows.append({
            "pair_id": "mrpc_pos_ignored",
            "group_id": "mg_pos",
            "dataset_source": "mrpc",
            "label": 1,
            "fine_label": "mrpc_paraphrase",
            "source_doc_id": "ms_pos_a",
            "candidate_doc_id": "ms_pos_b",
            "text_a": "The firm posted strong quarterly earnings ahead of analyst estimates.",
            "text_b": "Quarterly profits at the firm exceeded Wall Street forecasts.",
        })
        # Contaminated identical MRPC negative -> MUST be rejected!
        mrpc_rows.append({
            "pair_id": "mrpc_neg_dup",
            "group_id": "mg_dup",
            "dataset_source": "mrpc",
            "label": 0,
            "fine_label": "mrpc_non_paraphrase",
            "source_doc_id": "ms_dup_a",
            "candidate_doc_id": "ms_dup_b",
            "text_a": "Identical duplicated sentence appearing on both sides of the pair.",
            "text_b": "Identical duplicated sentence appearing on both sides of the pair.",
        })

        combined, stats = build_plagiarism_training_with_mrpc_hard_negatives(
            pd.DataFrame(pan_rows),
            pd.DataFrame(mrpc_rows),
            hard_negative_fraction=0.50,
            random_state=42,
        )
        self.assertEqual(list(combined.columns), STANDARD_PAIR_COLUMNS)
        self.assertGreaterEqual(stats["mrpc_added_total"], 1)
        self.assertEqual(stats["mrpc_candidates_rejected"], 1)
        self.assertNotIn("mrpc_pos_ignored", set(combined["pair_id"]))
        self.assertNotIn("hn_mrpc_mrpc_neg_dup", set(combined["pair_id"]))
        mrpc_added = combined[combined["dataset_source"] == "mrpc"]
        self.assertTrue((mrpc_added["label"] == 0).all())
        self.assertTrue((mrpc_added["fine_label"] == "mrpc_non_paraphrase_hard_negative").all())
        for k, v in stats["leakage_checks"].items():
            self.assertEqual(v, 0, f"Leakage in {k}: {v}")
        self.assertEqual(sum(verify_no_leakage(combined).values()), 0)

    def test_find_optimal_threshold_respects_max_fpr(self) -> None:
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.52, 0.58, 0.62, 0.68, 0.72, 0.85, 0.90, 0.95])
        # At default 0.50 -> FPR = 3/5 = 0.60; calibrating with max_fpr=0.20 picks ~0.60-0.65
        res = find_optimal_threshold(y_true, y_prob, max_fpr=0.20, min_recall=0.80)
        self.assertTrue(res["constraints_met"])
        self.assertLessEqual(res["fpr"], 0.20)
        self.assertGreaterEqual(res["recall"], 0.80)


if __name__ == "__main__":
    unittest.main()
