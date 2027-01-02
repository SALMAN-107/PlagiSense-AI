"""Unit and integration tests for Module 4 (src/semantic_detection.py & src/classifier.py)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.classifier import (
    MODEL_FAMILIES,
    load_model_bundle,
    predict_similarity_type,
    save_model_bundle,
    train_and_evaluate_models,
)
from src.semantic_detection import (
    FEATURE_COLUMNS,
    calculate_semantic_similarity,
    compute_char_ngram_similarity,
    compute_exact_match_indicator,
    compute_tfidf_cosine_batch,
    compute_word_ngram_similarity,
    extract_pair_features,
    fit_tfidf_vectorizer,
    generate_embeddings,
    rank_candidates_by_semantics,
)


class TestFeatureAndClassifierUnit(unittest.TestCase):
    """Fast deterministic unit tests for lexical features, training, saving, and prediction."""

    def test_lexical_and_exact_features(self) -> None:
        a = "Machine learning enables scalable natural language processing for plagiarism detection."
        b = "Machine learning enables scalable natural language processing for paraphrase detection."
        c = "Quantum electrodynamics describes light and matter interactions mathematically."

        self.assertGreater(compute_word_ngram_similarity(a, b, n=2), 0.5)
        self.assertLess(compute_word_ngram_similarity(a, c, n=2), 0.1)
        self.assertGreater(compute_char_ngram_similarity(a, b, n=4), 0.6)
        self.assertEqual(compute_exact_match_indicator(a, a), 1.0)
        self.assertEqual(compute_exact_match_indicator(a, b, min_substring_words=8), 1.0)
        self.assertEqual(compute_exact_match_indicator(a, c), 0.0)

        vec = fit_tfidf_vectorizer([a, b, c])
        sims = compute_tfidf_cosine_batch([a, a], [b, c], vectorizer=vec)
        self.assertEqual(sims.shape, (2,))
        self.assertGreater(sims[0], sims[1])

    def test_train_evaluate_save_and_predict_separation(self) -> None:
        rng = np.random.default_rng(42)

        def _make_split(n: int) -> tuple[pd.DataFrame, np.ndarray]:
            y = np.array([0, 1] * (n // 2))
            X = pd.DataFrame(
                {
                    "tfidf_cosine_similarity": np.clip(0.2 + 0.55 * y + rng.normal(0, 0.08, n), 0, 1),
                    "word_ngram_similarity": np.clip(0.1 + 0.45 * y + rng.normal(0, 0.08, n), 0, 1),
                    "char_ngram_similarity": np.clip(0.2 + 0.50 * y + rng.normal(0, 0.08, n), 0, 1),
                    "sbert_similarity": np.clip(0.25 + 0.58 * y + rng.normal(0, 0.06, n), 0, 1),
                    "exact_match_indicator": np.where((y == 1) & (rng.random(n) > 0.7), 1.0, 0.0),
                }
            )[FEATURE_COLUMNS]
            return X, y

        X_tr, y_tr = _make_split(120)
        X_va, y_va = _make_split(40)
        X_te, y_te = _make_split(40)

        trained, comp_df, best_name = train_and_evaluate_models(
            X_tr,
            y_tr,
            X_va,
            y_va,
            X_te,
            y_te,
            task_type="paraphrase_identification",
            label_names=("non_paraphrase", "paraphrase"),
        )
        self.assertEqual(set(comp_df["model_type"]), set(MODEL_FAMILIES))
        self.assertIn(best_name, MODEL_FAMILIES)
        self.assertGreater(float(comp_df.iloc[0]["test_f1"]), 0.85)

        vec = fit_tfidf_vectorizer(["sample train sentence one", "sample train sentence two"])
        best_obj = trained[best_name]
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_model_bundle(
                tmpdir,
                bundle_name="paraphrase_classifier",
                model_pipeline=best_obj["pipeline"],
                tfidf_vectorizer=vec,
                label_encoder=best_obj["label_encoder"],
                model_config={
                    "task_type": "paraphrase_identification",
                    "model_type": best_name,
                    "feature_columns": FEATURE_COLUMNS,
                },
            )
            for p in paths.values():
                self.assertTrue(p.exists())

            loaded = load_model_bundle(paths["bundle"])
            sample_feats = {
                "tfidf_cosine_similarity": 0.75,
                "word_ngram_similarity": 0.55,
                "char_ngram_similarity": 0.70,
                "sbert_similarity": 0.86,
                "exact_match_indicator": 0.0,
            }
            pred = predict_similarity_type(sample_feats, model_bundle=loaded)
            self.assertEqual(pred["prediction"], "paraphrase")
            self.assertIsNotNone(pred["model_confidence"])
            self.assertIsNotNone(pred["paraphrase_probability"])
            # Crucial invariant: paraphrase model must never emit a plagiarism_probability
            self.assertIsNone(pred["plagiarism_probability"])
            self.assertAlmostEqual(pred["semantic_similarity"], 0.86, places=5)
            self.assertIn("model_type", pred["model_info"])


    def test_training_rejects_malformed_or_non_finite_splits(self) -> None:
        X = pd.DataFrame(np.zeros((8, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        y = np.array([0, 1] * 4)
        with self.assertRaisesRegex(ValueError, "both classes"):
            train_and_evaluate_models(X, np.zeros(8), X, y, X, y, model_types=("logistic_regression",))
        bad = X.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            train_and_evaluate_models(bad, y, X, y, X, y, model_types=("logistic_regression",))
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            train_and_evaluate_models(X, y[:-1], X, y, X, y, model_types=("logistic_regression",))


class TestSBERTIntegration(unittest.TestCase):
    """Sentence-BERT embedding & semantic similarity integration tests."""

    def test_generate_embeddings_and_semantic_similarity(self) -> None:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            self.skipTest("sentence-transformers not installed.")

        embs = generate_embeddings(
            [
                "A dog is running across a grassy field.",
                "A canine sprints over a green lawn.",
                "Quarterly corporate tax filings are due in April.",
            ]
        )
        self.assertEqual(embs.shape[0], 3)
        self.assertEqual(embs.ndim, 2)

        sim_para = calculate_semantic_similarity(
            "A dog is running across a grassy field.",
            "A canine sprints over a green lawn.",
        )
        sim_diff = calculate_semantic_similarity(
            "A dog is running across a grassy field.",
            "Quarterly corporate tax filings are due in April.",
        )
        self.assertGreater(sim_para, sim_diff + 0.3)

        ranked = rank_candidates_by_semantics(
            "A dog runs on the grass.",
            {
                "doc_para": "A canine sprints over a green lawn.",
                "doc_unrel": "Quarterly corporate tax filings are due in April.",
            },
        )
        self.assertEqual(ranked[0]["doc_id"], "doc_para")
        self.assertEqual(ranked[0]["semantic_rank"], 1)

        feats_df = extract_pair_features(
            [
                (
                    "A dog is running across a grassy field.",
                    "A canine sprints over a green lawn.",
                )
            ]
        )
        self.assertEqual(list(feats_df.columns), FEATURE_COLUMNS)
        self.assertEqual(len(feats_df), 1)


class TestSavedModule4Artifacts(unittest.TestCase):
    """Integration checks on trained Joblib model bundles (skipped until notebook runs)."""

    def test_saved_bundles_exist_and_predict(self) -> None:
        para_bundle = Path("models/paraphrase_classifier_bundle.joblib")
        plag_bundle = Path("models/plagiarism_classifier_bundle.joblib")
        if not para_bundle.exists() or not plag_bundle.exists():
            self.skipTest("Saved model bundles not generated yet.")

        p_res = predict_similarity_type(
            {
                "tfidf_cosine_similarity": 0.45,
                "word_ngram_similarity": 0.25,
                "char_ngram_similarity": 0.42,
                "sbert_similarity": 0.84,
                "exact_match_indicator": 0.0,
            },
            bundle_path=para_bundle,
        )
        self.assertIn(p_res["prediction"], {"paraphrase", "non_paraphrase"})
        self.assertIsNotNone(p_res["paraphrase_probability"])
        self.assertIsNone(p_res["plagiarism_probability"])

        plag_res = predict_similarity_type(
            {
                "tfidf_cosine_similarity": 0.88,
                "word_ngram_similarity": 0.72,
                "char_ngram_similarity": 0.81,
                "sbert_similarity": 0.91,
                "exact_match_indicator": 1.0,
            },
            bundle_path=plag_bundle,
        )
        self.assertIn(plag_res["prediction"], {"plagiarism", "non_plagiarism"})
        self.assertIsNotNone(plag_res["plagiarism_probability"])
        self.assertIsNone(plag_res["paraphrase_probability"])


if __name__ == "__main__":
    unittest.main()
