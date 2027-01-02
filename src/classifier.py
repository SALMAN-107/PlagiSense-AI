"""ML classifier combining similarity features for paraphrase & plagiarism classification.

Module 4 (Part 2):
- Task 4: Train & compare Logistic Regression, Random Forest, and SVM with StandardScaler.
- Task 5: Evaluate Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix
  using leak-free train/validation/test splits (model selection strictly on validation F1).
- Task 6: Persist trained model, preprocessing pipeline, LabelEncoder, and config via Joblib.
- Task 7: Expose `predict_similarity_type(features)` returning prediction, model confidence,
  semantic similarity score, task-specific probability, and model metadata while clearly
  distinguishing model confidence from plagiarism probability.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    FEATURE_COLUMNS,
    extract_pair_features,
)

MODEL_FAMILIES = ("logistic_regression", "random_forest", "svm")
DEFAULT_MODELS_DIR = Path("models")


def build_classifier_pipeline(
    model_type: str,
    *,
    random_state: int = 42,
    class_weight: str | None = "balanced",
) -> Pipeline:
    """Create a scikit-learn Pipeline with StandardScaler and the requested classifier."""
    key = model_type.lower().strip()
    if key == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight=class_weight,
            random_state=random_state,
        )
    elif key == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
        )
    elif key == "svm":
        base_svc = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight=class_weight,
            random_state=random_state,
        )
        estimator = CalibratedClassifierCV(base_svc, cv=3, ensemble=False)
    else:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Choose from {MODEL_FAMILIES}."
        )

    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix components."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    roc = float(roc_auc_score(y_true, y_prob)) if y_prob is not None and len(np.unique(y_true)) > 1 else np.nan
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc, 4) if not np.isnan(roc) else np.nan,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
    }


def _to_feature_array(X: pd.DataFrame | np.ndarray, feature_columns: Sequence[str]) -> np.ndarray:
    """Validate and order features as a float64 2D numpy array."""
    if isinstance(X, pd.DataFrame):
        missing = [c for c in feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        return X[list(feature_columns)].to_numpy(dtype=np.float64)
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(feature_columns):
        raise ValueError(
            f"Expected {len(feature_columns)} features ({list(feature_columns)}), got {arr.shape[1]}"
        )
    return arr


def train_and_evaluate_models(
    X_train: pd.DataFrame | np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    X_val: pd.DataFrame | np.ndarray,
    y_val: Sequence[int] | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: Sequence[int] | np.ndarray,
    *,
    task_type: str = "paraphrase_identification",
    label_names: tuple[str, str] = ("non_paraphrase", "paraphrase"),
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    model_types: Sequence[str] = MODEL_FAMILIES,
    random_state: int = 42,
    class_weight: str | None = "balanced",
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, str]:
    """Train Logistic Regression, Random Forest, and SVM; select best by validation F1.

    Returns:
        trained_models: `{model_type: {"pipeline", "val_metrics", "test_metrics", "label_encoder"}}`
        comparison_df: Structured comparison table across all models.
        best_model_type: Model key with highest validation F1.
    """
    X_tr = _to_feature_array(X_train, feature_columns)
    X_va = _to_feature_array(X_val, feature_columns)
    X_te = _to_feature_array(X_test, feature_columns)

    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)
    y_te = np.asarray(y_test, dtype=int)

    # Fit LabelEncoder mapping string class names cleanly to [0, 1]
    label_encoder = LabelEncoder()
    label_encoder.fit(list(label_names))
    # Ensure index 0 -> label_names[0] and index 1 -> label_names[1] explicitly
    label_encoder.classes_ = np.array(list(label_names), dtype=object)

    trained_models: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for mtype in model_types:
        pipe = build_classifier_pipeline(
            mtype, random_state=random_state, class_weight=class_weight
        )

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0

        val_pred = pipe.predict(X_va)
        val_prob = pipe.predict_proba(X_va)[:, 1]
        val_metrics = _compute_metrics(y_va, val_pred, val_prob)

        t1 = time.perf_counter()
        test_pred = pipe.predict(X_te)
        test_prob = pipe.predict_proba(X_te)[:, 1]
        infer_time = time.perf_counter() - t1
        test_metrics = _compute_metrics(y_te, test_pred, test_prob)

        trained_models[mtype] = {
            "pipeline": pipe,
            "label_encoder": label_encoder,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "train_time_sec": round(train_time, 4),
            "inference_time_sec": round(infer_time, 4),
        }

        rows.append(
            {
                "task_type": task_type,
                "model_type": mtype,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_tn": test_metrics["tn"],
                "test_fp": test_metrics["fp"],
                "test_fn": test_metrics["fn"],
                "test_tp": test_metrics["tp"],
                "train_time_sec": round(train_time, 4),
                "test_inference_time_sec": round(infer_time, 4),
                "test_ms_per_sample": round((infer_time / max(len(X_te), 1)) * 1000.0, 4),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["val_f1", "val_roc_auc"], ascending=[False, False]
    ).reset_index(drop=True)
    best_model_type = str(comparison_df.loc[0, "model_type"])
    return trained_models, comparison_df, best_model_type


def save_model_bundle(
    output_dir: Path | str = DEFAULT_MODELS_DIR,
    *,
    bundle_name: str,
    model_pipeline: Pipeline,
    tfidf_vectorizer: Any,
    label_encoder: LabelEncoder,
    model_config: Mapping[str, Any],
) -> dict[str, Path]:
    """Save trained model, preprocessing artifacts, LabelEncoder, and config using Joblib."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    config_dict = dict(model_config)
    config_dict.setdefault("saved_at_utc", datetime.now(timezone.utc).isoformat())

    # 1. Individual artifacts (matching Task 6 deliverables explicitly)
    model_path = out_path / f"{bundle_name}_model.joblib"
    prep_path = out_path / f"{bundle_name}_preprocessing.joblib"
    le_path = out_path / f"{bundle_name}_label_encoder.joblib"
    cfg_path = out_path / f"{bundle_name}_config.json"
    bundle_path = out_path / f"{bundle_name}_bundle.joblib"

    preprocessing_artifacts = {
        "scaler": model_pipeline.named_steps.get("scaler"),
        "tfidf_vectorizer": tfidf_vectorizer,
        "feature_columns": list(config_dict.get("feature_columns", FEATURE_COLUMNS)),
        "sbert_model_name": config_dict.get("sbert_model_name", DEFAULT_SBERT_MODEL),
    }

    joblib.dump(model_pipeline, model_path)
    joblib.dump(preprocessing_artifacts, prep_path)
    joblib.dump(label_encoder, le_path)
    cfg_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    # 2. Unified single-file bundle for convenient inference loading
    unified_bundle = {
        "pipeline": model_pipeline,
        "tfidf_vectorizer": tfidf_vectorizer,
        "label_encoder": label_encoder,
        "config": config_dict,
    }
    joblib.dump(unified_bundle, bundle_path)

    return {
        "bundle": bundle_path,
        "model": model_path,
        "preprocessing": prep_path,
        "label_encoder": le_path,
        "config": cfg_path,
    }


def load_model_bundle(bundle_path: Path | str) -> dict[str, Any]:
    """Load a saved unified Joblib model bundle."""
    return joblib.load(Path(bundle_path))


def _derive_similarity_type(row_feats: Mapping[str, float]) -> str:
    """Categorize lexical vs semantic similarity pattern independently of plagiarism status."""
    exact_flag = float(row_feats.get("exact_match_indicator", 0.0))
    word_sim = float(row_feats.get("word_ngram_similarity", 0.0))
    tfidf_sim = float(row_feats.get("tfidf_cosine_similarity", 0.0))
    sbert_sim = float(row_feats.get("sbert_similarity", 0.0))

    if exact_flag >= 1.0 or word_sim >= 0.80:
        return "exact_or_near_exact_match"
    if sbert_sim >= 0.65 and word_sim < 0.45:
        return "semantic_paraphrase"
    if sbert_sim >= 0.50 or tfidf_sim >= 0.40 or word_sim >= 0.25:
        return "moderate_lexical_or_semantic_overlap"
    return "dissimilar"


def _coerce_features_dataframe(
    features: Mapping[str, float] | pd.Series | pd.DataFrame | Sequence[float] | np.ndarray,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Convert single or batch feature inputs into a DataFrame ordered by `feature_columns`."""
    if isinstance(features, pd.DataFrame):
        missing = [c for c in feature_columns if c not in features.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        return features[list(feature_columns)].astype(float).reset_index(drop=True)

    if isinstance(features, pd.Series):
        return pd.DataFrame([{c: float(features[c]) for c in feature_columns}])

    if isinstance(features, Mapping):
        missing = [c for c in feature_columns if c not in features]
        if missing:
            raise ValueError(f"Missing required feature keys: {missing}")
        return pd.DataFrame([{c: float(features[c]) for c in feature_columns}])

    arr = np.asarray(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(feature_columns):
        raise ValueError(
            f"Expected {len(feature_columns)} features ({list(feature_columns)}), got {arr.shape[1]}"
        )
    return pd.DataFrame(arr, columns=list(feature_columns))


def predict_similarity_type(
    features: Mapping[str, float] | pd.Series | pd.DataFrame | Sequence[float] | np.ndarray | None = None,
    *,
    model_bundle: Mapping[str, Any] | None = None,
    bundle_path: Path | str | None = None,
    text1: str | None = None,
    text2: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Predict similarity / classification outcome with explicit confidence vs plagiarism separation.

    Args:
        features: Extracted 5-feature dict/Series/array/DataFrame matching `FEATURE_COLUMNS`.
            If `None`, `text1` and `text2` must be provided to extract features automatically.
        model_bundle: Loaded bundle dict from `load_model_bundle()`.
        bundle_path: Path to a saved `*_bundle.joblib` file (defaults to
            `models/paraphrase_classifier_bundle.joblib` if neither bundle nor path is supplied).
        text1, text2: Optional raw texts used when `features is None`.

    Returns:
        For a single sample: dict containing `prediction`, `predicted_label`, `similarity_type`,
        `model_confidence`, `positive_class_probability`, `paraphrase_probability`,
        `plagiarism_probability`, `semantic_similarity`, and `model_info`.
        For multi-row DataFrame/2D array inputs: list of such dicts.
    """
    if model_bundle is None:
        resolved_path = Path(bundle_path or (DEFAULT_MODELS_DIR / "paraphrase_classifier_bundle.joblib"))
        model_bundle = load_model_bundle(resolved_path)

    pipeline: Pipeline = model_bundle["pipeline"]
    label_encoder: LabelEncoder | None = model_bundle.get("label_encoder")
    config: Mapping[str, Any] = model_bundle.get("config", {})
    feature_columns = list(config.get("feature_columns", FEATURE_COLUMNS))
    task_type = str(config.get("task_type", "paraphrase_identification"))
    sbert_model_name = str(config.get("sbert_model_name", DEFAULT_SBERT_MODEL))

    single_input = False
    if features is None:
        if text1 is None or text2 is None:
            raise ValueError("Provide either `features` or both `text1` and `text2`.")
        feat_df = extract_pair_features(
            [(text1, text2)],
            vectorizer=model_bundle.get("tfidf_vectorizer"),
            sbert_model_name=sbert_model_name,
        )
        single_input = True
    else:
        if isinstance(features, (Mapping, pd.Series)):
            single_input = True
        elif isinstance(features, (np.ndarray, list, tuple)) and np.asarray(features).ndim == 1:
            single_input = True
        feat_df = _coerce_features_dataframe(features, feature_columns)

    X = feat_df[feature_columns].to_numpy(dtype=np.float64)
    pred_ids = pipeline.predict(X)
    probs = pipeline.predict_proba(X) if hasattr(pipeline, "predict_proba") else None

    model_info = {
        "model_type": config.get("model_type", type(pipeline.named_steps["clf"]).__name__),
        "task_type": task_type,
        "sbert_model": sbert_model_name,
        "feature_columns": feature_columns,
        "confidence_vs_plagiarism_note": (
            "model_confidence is the classifier's probability for its predicted label "
            "under task_type; plagiarism_probability is populated ONLY when "
            "task_type == 'plagiarism_detection' and is None for paraphrase models."
        ),
    }

    outputs: list[dict[str, Any]] = []
    for i in range(len(feat_df)):
        pred_int = int(pred_ids[i])
        if label_encoder is not None and pred_int < len(label_encoder.classes_):
            pred_name = str(label_encoder.inverse_transform([pred_int])[0])
        else:
            pred_name = str(pred_int)

        row_dict = feat_df.iloc[i].to_dict()
        sem_sim = float(row_dict.get("sbert_similarity", 0.0))

        if probs is not None:
            pos_prob = float(probs[i, 1])
            conf = float(np.max(probs[i]))
        else:
            pos_prob = None
            conf = None

        outputs.append(
            {
                "prediction": pred_name,
                "predicted_label": pred_int,
                "similarity_type": _derive_similarity_type(row_dict),
                "model_confidence": round(conf, 6) if conf is not None else None,
                "positive_class_probability": round(pos_prob, 6) if pos_prob is not None else None,
                "paraphrase_probability": (
                    round(pos_prob, 6)
                    if (pos_prob is not None and task_type == "paraphrase_identification")
                    else None
                ),
                "plagiarism_probability": (
                    round(pos_prob, 6)
                    if (pos_prob is not None and task_type == "plagiarism_detection")
                    else None
                ),
                "semantic_similarity": round(sem_sim, 6),
                "model_info": model_info,
            }
        )

    if single_input:
        return outputs[0]
    return outputs


def find_optimal_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    max_fpr: float | None = None,
    min_recall: float = 0.0,
    thresholds: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Select a calibrated probability threshold on validation data to manage FPR vs recall.

    Addresses high FPR observed on hard negatives (e.g., MRPC SVM 39.3% FPR at 0.50 cutoff)
    without retraining or overwriting saved model bundles.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays with equal shape.")
    grid = (
        np.linspace(0.05, 0.95, 181)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )

    best: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None
    neg_total = max(int(np.sum(yt == 0)), 1)

    for thr in grid:
        preds = (yp >= thr).astype(int)
        prec = float(precision_score(yt, preds, zero_division=0))
        rec = float(recall_score(yt, preds, zero_division=0))
        f1 = float(f1_score(yt, preds, zero_division=0))
        fp = int(np.sum((preds == 1) & (yt == 0)))
        fpr = fp / neg_total
        cand = {
            "threshold": round(float(thr), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "fp": fp,
            "constraints_met": bool(
                rec >= min_recall and (max_fpr is None or fpr <= max_fpr)
            ),
        }
        if best_fallback is None or (cand["f1"], -cand["fpr"]) > (
            best_fallback["f1"], -best_fallback["fpr"]
        ):
            best_fallback = cand
        if cand["constraints_met"]:
            if best is None or (cand["f1"], -cand["fpr"]) > (best["f1"], -best["fpr"]):
                best = cand

    return best if best is not None else best_fallback  # type: ignore[return-value]
