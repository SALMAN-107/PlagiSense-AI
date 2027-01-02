"""Tests for reproducible model retraining, feature engineering, backup, and threshold tuning."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_training import (
    ENGINEERED_FEATURE_COLUMNS,
    add_engineered_features,
    backup_production_models,
    compute_full_evaluation_metrics,
    save_candidate_bundle,
    train_tuned_candidate_classifier,
    tune_threshold_on_validation,
)
from src.semantic_detection import FEATURE_COLUMNS


class TestModelTrainingPipeline(unittest.TestCase):
    """Deterministic checks for feature engineering, tuning, metrics, and safety guards."""

    def test_engineered_features_and_full_metrics(self) -> None:
        base = pd.DataFrame(
            [
                [0.8, 0.7, 0.85, 0.92, 1.0],
                [0.1, 0.0, 0.15, 0.65, 0.0],
            ],
            columns=FEATURE_COLUMNS,
        )
        eng = add_engineered_features(
            base,
            ["a b c d e", "a b c d"],
            ["a b c d e", "x y"],
        )
        self.assertEqual(list(eng.columns), ENGINEERED_FEATURE_COLUMNS)
        self.assertAlmostEqual(float(eng.iloc[0]["semantic_minus_word_gap"]), 0.22, places=5)
        self.assertAlmostEqual(float(eng.iloc[1]["length_ratio_min"]), 0.5, places=5)

        m = compute_full_evaluation_metrics(
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0.1, 0.3, 0.6, 0.2, 0.9, 0.7, 0.4, 0.8],
            threshold=0.50,
            sample_roles=["easy_negative", "hard_negative", "hard_negative", "easy_negative",
                          "positive", "positive", "positive", "positive"],
        )
        self.assertEqual(m["confusion_matrix"], [[3, 1], [1, 3]])
        self.assertAlmostEqual(m["fpr"], 0.25, places=4)
        self.assertAlmostEqual(m["fnr"], 0.25, places=4)
        self.assertAlmostEqual(m["macro_f1"], 0.75, places=4)
        self.assertAlmostEqual(m["hard_neg_fpr"], 0.50, places=4)

    def test_val_tuning_threshold_and_candidate_save_guard(self) -> None:
        rng = np.random.default_rng(7)

        def _split(n: int) -> tuple[pd.DataFrame, np.ndarray]:
            y = np.array([0, 1] * (n // 2))
            base = pd.DataFrame(
                {
                    "tfidf_cosine_similarity": np.clip(0.15 + 0.55 * y + rng.normal(0, 0.08, n), 0, 1),
                    "word_ngram_similarity": np.clip(0.10 + 0.45 * y + rng.normal(0, 0.08, n), 0, 1),
                    "char_ngram_similarity": np.clip(0.20 + 0.50 * y + rng.normal(0, 0.08, n), 0, 1),
                    "sbert_similarity": np.clip(0.25 + 0.55 * y + rng.normal(0, 0.08, n), 0, 1),
                    "exact_match_indicator": np.where((y == 1) & (rng.random(n) > 0.7), 1.0, 0.0),
                }
            )[FEATURE_COLUMNS]
            eng = add_engineered_features(base, ["a b c d"] * n, ["a b c d"] * n)
            return eng, y

        X_tr, y_tr = _split(80)
        X_va, y_va = _split(40)
        trained = train_tuned_candidate_classifier(
            X_tr, y_tr, X_va, y_va,
            task_type="plagiarism_detection",
            label_names=("non_plagiarism", "plagiarism"),
            random_state=42,
        )
        self.assertGreater(trained["val_tuned_metrics"]["macro_f1"], 0.85)
        self.assertIn(trained["model_type"], {"logistic_regression", "random_forest", "svm"})

        # Production models/ path must be refused
        with self.assertRaisesRegex(ValueError, "overwrite"):
            save_candidate_bundle(
                "models",
                bundle_name="plagiarism_classifier",
                trained=trained,
                tfidf_vectorizer=None,
                test_metrics={},
                training_data_source="test",
            )

        # Backup helper preserves files and creates SHA-256 manifest
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "models"
            bak = Path(tmp) / "backup"
            src.mkdir()
            (src / "sample_config.json").write_text('{"v": 1}', encoding="utf-8")
            info = backup_production_models(src, bak)
            self.assertEqual(info["file_count"], 1)
            self.assertTrue((bak / "sample_config.json").exists())
            manifest = json.loads((bak / "backup_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("sample_config.json", manifest["files"])

        # Threshold tuner improves imbalanced/shifted cutoff
        t_res = tune_threshold_on_validation(
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0.2, 0.3, 0.55, 0.58, 0.72, 0.80, 0.85, 0.92],
        )
        self.assertGreater(t_res["threshold"], 0.55)
        self.assertEqual(t_res["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
