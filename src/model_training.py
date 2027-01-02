"""Reproducible classifier retraining, feature engineering, tuning, and backup utilities.

Supports both PlagiSense AI classifiers:
1. `plagiarism_classifier` (`task_type="plagiarism_detection"`)
2. `paraphrase_classifier` (`task_type="paraphrase_identification"`)

Design invariants:
- Never overwrites production models in `models/`. Original bundles are backed up to
  `models/backups/v1_original/` with SHA-256 checksums; candidate models are saved
  separately under `models/candidates/v2/`.
- Hyperparameters and decision thresholds are tuned strictly on validation data; the
  independent test set is touched ONLY once for final side-by-side evaluation.
- Model selection optimizes Macro F1 (balanced precision/recall across both classes),
  NOT accuracy alone.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn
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

from src.classifier import save_model_bundle
from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    FEATURE_COLUMNS,
    extract_pair_features,
    fit_tfidf_vectorizer,
)

MODEL_TRAINING_VERSION = "2.0.0-candidate"

ENGINEERED_FEATURE_COLUMNS: list[str] = [
    *FEATURE_COLUMNS,
    "semantic_minus_word_gap",
    "lexical_mean",
    "lexical_max",
    "semantic_x_lexical",
    "length_ratio_min",
]


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def backup_production_models(
    models_dir: Path | str = "models",
    backup_dir: Path | str = "models/backups/v1_original",
) -> dict[str, Any]:
    """Copy existing top-level production model artifacts into a checksummed backup folder."""
    src_root = Path(models_dir)
    dst_root = Path(backup_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    manifest_path = dst_root / "backup_manifest.json"

    backed_up: dict[str, dict[str, Any]] = {}
    for entry in sorted(src_root.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix not in {".joblib", ".json"}:
            continue
        target = dst_root / entry.name
        if not target.exists():
            shutil.copy2(entry, target)
        backed_up[entry.name] = {
            "bytes": int(target.stat().st_size),
            "sha256": file_sha256(target),
        }

    manifest = {
        "backup_dir": str(dst_root).replace("\\", "/"),
        "source_dir": str(src_root).replace("\\", "/"),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(backed_up),
        "files": backed_up,
    }
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def add_engineered_features(
    base_features: pd.DataFrame,
    texts_a: Sequence[str],
    texts_b: Sequence[str],
) -> pd.DataFrame:
    """Append domain-motivated interaction and length-symmetry features to base 5 features."""
    if len(base_features) != len(texts_a) or len(texts_a) != len(texts_b):
        raise ValueError("base_features, texts_a, and texts_b must have equal length.")
    out = base_features[FEATURE_COLUMNS].copy().astype(np.float32).reset_index(drop=True)
    tf = out["tfidf_cosine_similarity"].to_numpy()
    wn = out["word_ngram_similarity"].to_numpy()
    cn = out["char_ngram_similarity"].to_numpy()
    sb = out["sbert_similarity"].to_numpy()

    lex_mean = (tf + wn + cn) / 3.0
    lex_max = np.maximum(np.maximum(tf, wn), cn)
    len_ratios = np.array(
        [
            min(len(str(a).split()), len(str(b).split()))
            / max(len(str(a).split()), len(str(b).split()), 1)
            for a, b in zip(texts_a, texts_b)
        ],
        dtype=np.float32,
    )

    out["semantic_minus_word_gap"] = (sb - wn).astype(np.float32)
    out["lexical_mean"] = lex_mean.astype(np.float32)
    out["lexical_max"] = lex_max.astype(np.float32)
    out["semantic_x_lexical"] = (sb * lex_mean).astype(np.float32)
    out["length_ratio_min"] = len_ratios
    return out[ENGINEERED_FEATURE_COLUMNS]


def build_feature_matrix(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    *,
    vectorizer: Any,
    sbert_model_name: str = DEFAULT_SBERT_MODEL,
) -> pd.DataFrame:
    """Extract base 5 features plus engineered interaction/length features."""
    base = extract_pair_features(
        list(zip(texts_a, texts_b)),
        vectorizer=vectorizer,
        sbert_model_name=sbert_model_name,
    )
    return add_engineered_features(base, texts_a, texts_b)


def compute_full_evaluation_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.50,
    sample_roles: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute all required binary classification metrics including Macro F1, FPR, and FNR."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    preds = (yp >= threshold).astype(int)
    cm = confusion_matrix(yt, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    roc = (
        float(roc_auc_score(yt, yp))
        if len(np.unique(yt)) > 1
        else float("nan")
    )
    metrics: dict[str, Any] = {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(yt, preds)), 4),
        "precision": round(float(precision_score(yt, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(yt, preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
    }
    if sample_roles is not None:
        roles = np.asarray(list(sample_roles))
        hn_mask = roles == "hard_negative"
        if np.any(hn_mask):
            hn_fp = int(np.sum((preds == 1) & hn_mask))
            hn_n = int(np.sum(hn_mask))
            metrics["hard_neg_fp"] = hn_fp
            metrics["hard_neg_total"] = hn_n
            metrics["hard_neg_fpr"] = round(hn_fp / hn_n, 4)
    return metrics


def tune_threshold_on_validation(
    y_val: Sequence[int] | np.ndarray,
    val_prob: Sequence[float] | np.ndarray,
    *,
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Tune decision threshold strictly on validation probabilities maximizing Macro F1."""
    yt = np.asarray(y_val, dtype=int)
    yp = np.asarray(val_prob, dtype=float)
    grid = (
        np.linspace(0.10, 0.90, 161)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    best: dict[str, Any] | None = None
    for thr in grid:
        m = compute_full_evaluation_metrics(yt, yp, threshold=float(thr))
        key = (
            m["macro_f1"],
            m["f1"],
            -abs(m["fpr"] - m["fnr"]),  # prefer balanced FPR vs FNR on ties
            -abs(float(thr) - 0.50),
        )
        if best is None or key > best["_key"]:
            best = {**m, "_key": key}
    assert best is not None
    best.pop("_key", None)
    return best


def _candidate_model_grid(random_state: int) -> list[tuple[str, dict[str, Any], Pipeline]]:
    """Small, principled, reproducible validation grid for all 3 model families."""
    candidates: list[tuple[str, dict[str, Any], Pipeline]] = []
    for c_val in (0.1, 0.3, 1.0, 3.0, 10.0):
        candidates.append(
            (
                "logistic_regression",
                {"C": c_val, "class_weight": "balanced"},
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                C=c_val,
                                max_iter=1000,
                                class_weight="balanced",
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            )
        )
    for max_depth in (4, 8, None):
        for min_leaf in (1, 2, 4):
            candidates.append(
                (
                    "random_forest",
                    {
                        "n_estimators": 200,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_leaf,
                        "class_weight": "balanced",
                    },
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "clf",
                                RandomForestClassifier(
                                    n_estimators=200,
                                    max_depth=max_depth,
                                    min_samples_leaf=min_leaf,
                                    class_weight="balanced",
                                    random_state=random_state,
                                    n_jobs=1,
                                ),
                            ),
                        ]
                    ),
                )
            )
    for c_val in (0.3, 1.0, 3.0, 10.0):
        for gamma in ("scale", "auto"):
            candidates.append(
                (
                    "svm",
                    {"C": c_val, "gamma": gamma, "class_weight": "balanced"},
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "clf",
                                CalibratedClassifierCV(
                                    SVC(
                                        kernel="rbf",
                                        C=c_val,
                                        gamma=gamma,
                                        class_weight="balanced",
                                        random_state=random_state,
                                    ),
                                    cv=3,
                                    ensemble=False,
                                ),
                            ),
                        ]
                    ),
                )
            )
    return candidates


def train_tuned_candidate_classifier(
    X_train: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray,
    X_val: pd.DataFrame,
    y_val: Sequence[int] | np.ndarray,
    *,
    task_type: str,
    label_names: tuple[str, str],
    feature_columns: Sequence[str] = ENGINEERED_FEATURE_COLUMNS,
    random_state: int = 42,
) -> dict[str, Any]:
    """Tune hyperparameters & decision threshold strictly on validation data.

    Selects winner by validation **Macro F1** (balanced precision/recall across classes).
    """
    X_tr = X_train[list(feature_columns)].to_numpy(dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=int)
    X_va = X_val[list(feature_columns)].to_numpy(dtype=np.float64)
    y_va = np.asarray(y_val, dtype=int)

    t0 = time.perf_counter()
    leaderboard: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for model_type, params, pipe in _candidate_model_grid(random_state=random_state):
        pipe.fit(X_tr, y_tr)
        val_prob = pipe.predict_proba(X_va)[:, 1]
        val_default = compute_full_evaluation_metrics(y_va, val_prob, threshold=0.50)
        val_tuned = tune_threshold_on_validation(y_va, val_prob)

        row = {
            "model_type": model_type,
            "params": json.dumps(params, sort_keys=True),
            "val_macro_f1_050": val_default["macro_f1"],
            "val_f1_050": val_default["f1"],
            "val_roc_auc": val_default["roc_auc"],
            "val_tuned_threshold": val_tuned["threshold"],
            "val_macro_f1_tuned": val_tuned["macro_f1"],
            "val_f1_tuned": val_tuned["f1"],
            "val_precision_tuned": val_tuned["precision"],
            "val_recall_tuned": val_tuned["recall"],
            "val_fpr_tuned": val_tuned["fpr"],
            "val_fnr_tuned": val_tuned["fnr"],
        }
        leaderboard.append(row)

        sort_key = (
            val_tuned["macro_f1"],
            val_tuned["f1"],
            val_default["roc_auc"] or 0.0,
            -val_tuned["fpr"],
        )
        if best_entry is None or sort_key > best_entry["_sort_key"]:
            best_entry = {
                "_sort_key": sort_key,
                "model_type": model_type,
                "params": params,
                "pipeline": pipe,
                "val_default_metrics": val_default,
                "val_tuned_metrics": val_tuned,
                "decision_threshold": float(val_tuned["threshold"]),
            }

    assert best_entry is not None
    best_entry.pop("_sort_key", None)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(list(label_names), dtype=object)

    best_entry["label_encoder"] = label_encoder
    best_entry["feature_columns"] = list(feature_columns)
    best_entry["task_type"] = task_type
    best_entry["training_time_sec"] = round(time.perf_counter() - t0, 4)
    best_entry["leaderboard"] = pd.DataFrame(leaderboard).sort_values(
        by=["val_macro_f1_tuned", "val_f1_tuned", "val_roc_auc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return best_entry


def save_candidate_bundle(
    output_dir: Path | str,
    *,
    bundle_name: str,
    trained: Mapping[str, Any],
    tfidf_vectorizer: Any,
    test_metrics: Mapping[str, Any],
    training_data_source: str,
    random_state: int = 42,
    sbert_model_name: str = DEFAULT_SBERT_MODEL,
) -> dict[str, Path]:
    """Save a candidate retrained bundle separately (never overwrites production `models/`)."""
    out = Path(output_dir).resolve()
    if out == Path("models").resolve():
        raise ValueError(
            "Refusing to overwrite top-level production `models/` directory. "
            "Use a separate candidate path such as `models/candidates/v2`."
        )
    config = {
        "model_version": MODEL_TRAINING_VERSION,
        "task_type": trained["task_type"],
        "model_type": trained["model_type"],
        "best_hyperparameters": trained["params"],
        "decision_threshold": trained["decision_threshold"],
        "sbert_model_name": sbert_model_name,
        "feature_columns": list(trained["feature_columns"]),
        "training_data_source": training_data_source,
        "random_state": random_state,
        "sklearn_version": sklearn.__version__,
        "val_metrics_default_050": trained["val_default_metrics"],
        "val_metrics_tuned": trained["val_tuned_metrics"],
        "test_metrics_tuned": dict(test_metrics),
        "training_time_sec": trained["training_time_sec"],
    }
    return save_model_bundle(
        out,
        bundle_name=bundle_name,
        model_pipeline=trained["pipeline"],
        tfidf_vectorizer=tfidf_vectorizer,
        label_encoder=trained["label_encoder"],
        model_config=config,
    )
