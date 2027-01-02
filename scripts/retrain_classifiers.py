"""Reproducible training & independent evaluation script for both PlagiSense AI classifiers.

Modes:
- `--mode real`: Trains on materialized sentence-level / hard-negative CSVs from `datasets/`.
  Cleanly fails with `git lfs install && git lfs pull` instructions if LFS pointers are unpulled.
- `--mode diagnostic`: Runs the exact same pipeline end-to-end on a leak-free, group-disjoint
  train/val/independent-test diagnostic suite for both tasks (plagiarism & paraphrase),
  backing up `models/` to `models/backups/v1_original/` and saving candidate v2 bundles
  separately to `models/candidates/v2/` (NEVER replacing production models!).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import load_model_bundle
from src.hard_negative_pipeline import validate_hard_negative_pair
from src.model_training import (
    ENGINEERED_FEATURE_COLUMNS,
    backup_production_models,
    build_feature_matrix,
    compute_full_evaluation_metrics,
    save_candidate_bundle,
    train_tuned_candidate_classifier,
)
from src.semantic_detection import DEFAULT_SBERT_MODEL, FEATURE_COLUMNS, extract_pair_features, fit_tfidf_vectorizer
from src.sentence_dataset_pipeline import read_verified_csv


def _build_diagnostic_plagiarism_splits() -> pd.DataFrame:
    """15 completely disjoint academic topics: 6 train, 4 val, 5 independent test.

    Each topic contributes 4 positive tiers (exact, light, moderate, heavy),
    1 easy negative, and 4 hard negatives (same-topic-diff-facts, shared-terminology,
    textbook-definition, similar-vocab-diff-meaning).
    """
    from reports.evaluate_hard_negatives import build_topic_grouped_suite

    base = build_topic_grouped_suite()
    # Add 3 extra dedicated validation topics so train/val/test are strictly disjoint
    val_topics = [
        {
            "topic": "robotics",
            "src": "Autonomous warehouse robots navigate narrow storage aisles using lidar sensors to avoid moving workers safely.",
            "exact": "Autonomous warehouse robots navigate narrow storage aisles using lidar sensors to avoid moving workers safely.",
            "light": "Autonomous warehouse robots travel narrow storage aisles using lidar sensors to avoid moving staff safely.",
            "moderate": "Self-guided depot machines weave through tight shelf corridors with laser scanning to stay clear of personnel.",
            "heavy": "Driverless stockroom carts steer between tall racks by bouncing light beams so they never bump employees.",
            "easy_neg": "Renaissance sculptors polished Carrara marble blocks using fine abrasive sands and linen cloths.",
            "hn": {
                "same_topic_different_facts": "Warehouse managers schedule quarterly forklift battery inspections and update aisle safety markings.",
                "shared_academic_terminology": "SLAM algorithms fuse wheel odometry and lidar point clouds to build indoor occupancy maps.",
                "generic_textbook_definition": "Robotics integrates mechanical engineering, electronics, and computer science to automate physical tasks.",
                "similar_vocabulary_different_meaning": "Autonomous teams navigated narrow budget aisles while workers avoided moving legacy servers.",
                "related_concepts_not_copied": "Conveyor sorting belts weigh outgoing cardboard parcels automatically before loading dock dispatch.",
                "high_semantic_independent": "Industrial robotic arms rely on force-torque feedback sensors to assemble delicate electronic housings reliably.",
            },
        },
        {
            "topic": "geology",
            "src": "Tectonic plate subduction beneath continental margins drives deep oceanic trench formation and explosive arc volcanism.",
            "exact": "Tectonic plate subduction beneath continental margins drives deep oceanic trench formation and explosive arc volcanism.",
            "light": "Tectonic plate subduction under continental margins causes deep ocean trench formation and explosive arc volcanism.",
            "moderate": "When oceanic crust sinks below continental edges, deep seafloor canyons form alongside violent volcanic chains.",
            "heavy": "One Earth slab diving beneath another carves huge underwater valleys and fuels fiery mountain ranges.",
            "easy_neg": "Pastry chefs laminate cold butter sheets into croissant dough through repeated rolling folds.",
            "hn": {
                "same_topic_different_facts": "Mineralogists catalog quartz crystal symmetry using polarized light microscopes inside university labs.",
                "shared_academic_terminology": "Seismic wave velocities refract abruptly across mantle transition zones separating dense silicate layers.",
                "generic_textbook_definition": "Geology is the scientific study of Earth's solid materials, internal structure, and historical processes.",
                "similar_vocabulary_different_meaning": "Deep continental margins separated explosive corporate formations across volcanic quarterly market arcs.",
                "related_concepts_not_copied": "River delta sediments accumulate fine silt deposits gradually along low-gradient coastal plains.",
                "high_semantic_independent": "Transform plate boundaries generate frequent shallow crustal earthquakes as adjacent lithospheric blocks grind laterally.",
            },
        },
        {
            "topic": "linguistics",
            "src": "Bilingual children often alternate smoothly between two languages within a single conversation depending on social context.",
            "exact": "Bilingual children often alternate smoothly between two languages within a single conversation depending on social context.",
            "light": "Bilingual kids frequently switch smoothly between two languages inside a single conversation based on social context.",
            "moderate": "Young speakers raised with dual tongues naturally blend grammar systems mid-dialogue according to who is listening.",
            "heavy": "Kids growing up with two speeches flip easily between them mid-chat to fit whoever surrounds them.",
            "easy_neg": "Astronomical clockmakers carve brass gear teeth carefully to track lunar phase rotations.",
            "hn": {
                "same_topic_different_facts": "University language departments digitize endangered oral folklore recordings for long-term archival access.",
                "shared_academic_terminology": "Phonological awareness enables early readers to segment spoken syllables into individual consonant and vowel sounds.",
                "generic_textbook_definition": "Syntax describes the grammatical rules governing how words combine into coherent phrases and sentences.",
                "similar_vocabulary_different_meaning": "Dual software languages alternated smoothly inside conversation widgets depending on client display context.",
                "related_concepts_not_copied": "Historical etymologists trace medieval loanwords migrating across Mediterranean maritime trade routes.",
                "high_semantic_independent": "Code-switching serves pragmatic identity functions among multilingual communities during informal peer interactions.",
            },
        },
    ]

    extra_rows: list[dict[str, Any]] = []
    for t in val_topics:
        tp, src = t["topic"], t["src"]
        for ptype in ("exact_copy", "light_paraphrase", "moderate_paraphrase", "heavy_paraphrase"):
            key = ptype.split("_")[0]
            extra_rows.append({"topic": tp, "split": "val", "label": 1, "sample_role": "positive", "subtype": ptype, "text_a": src, "text_b": t[key]})
        extra_rows.append({"topic": tp, "split": "val", "label": 0, "sample_role": "easy_negative", "subtype": "easy_unrelated", "text_a": src, "text_b": t["easy_neg"]})
        for htype, htxt in t["hn"].items():
            extra_rows.append({"topic": tp, "split": "val", "label": 0, "sample_role": "hard_negative", "subtype": htype, "text_a": src, "text_b": htxt})

    # Also move 1 train topic ("edu") to val -> train=6 (66), val=4 (44), test=5 (55)
    base_mod = base.copy()
    base_mod.loc[base_mod["topic"] == "edu", "split"] = "val"
    return pd.concat([base_mod, pd.DataFrame(extra_rows)], ignore_index=True)


def _build_diagnostic_paraphrase_splits(plag_df: pd.DataFrame) -> pd.DataFrame:
    """Paraphrase task shares disjoint topic splits:
    - positive (1): light, moderate, heavy paraphrases (plus exact copy)
    - negative (0): semantically related hard negatives + easy unrelated
    """
    out = plag_df.copy()
    return out


def _verify_disjoint_splits(df: pd.DataFrame, group_col: str) -> dict[str, int]:
    splits = ("train", "val", "test")
    sets = {sp: set(df.loc[df["split"] == sp, group_col].astype(str)) for sp in splits}
    group_ov = len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])
    t_sets = {
        sp: set(df.loc[df["split"] == sp, "text_a"].astype(str)) | set(df.loc[df["split"] == sp, "text_b"].astype(str))
        for sp in splits
    }
    text_ov = len(t_sets["train"] & t_sets["val"]) + len(t_sets["train"] & t_sets["test"]) + len(t_sets["val"] & t_sets["test"])
    return {"group_overlap": group_ov, "text_overlap": text_ov}


def _evaluate_task(
    *,
    task_name: str,
    bundle_name: str,
    task_type: str,
    label_names: tuple[str, str],
    df: pd.DataFrame,
    group_col: str,
    original_bundle_path: Path,
    candidate_dir: Path,
    data_source_label: str,
    random_state: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    leak = _verify_disjoint_splits(df, group_col)
    if leak["group_overlap"] != 0 or leak["text_overlap"] != 0:
        raise RuntimeError(f"Data leakage detected for {bundle_name}: {leak}")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Hard-negative contamination audit on training negatives
    hn_rows = df[df["sample_role"] == "hard_negative"] if "sample_role" in df.columns else pd.DataFrame()
    vec = fit_tfidf_vectorizer(list(train_df["text_a"]) + list(train_df["text_b"]), ngram_range=(1, 2))
    X_tr = build_feature_matrix(list(train_df["text_a"]), list(train_df["text_b"]), vectorizer=vec)
    X_va = build_feature_matrix(list(val_df["text_a"]), list(val_df["text_b"]), vectorizer=vec)
    X_te = build_feature_matrix(list(test_df["text_a"]), list(test_df["text_b"]), vectorizer=vec)

    if not hn_rows.empty:
        hn_feats = extract_pair_features(list(zip(hn_rows["text_a"], hn_rows["text_b"])), vectorizer=vec)
        contaminated = sum(
            not validate_hard_negative_pair(
                r.text_a, r.text_b,
                word_ngram_similarity=float(f.word_ngram_similarity),
                tfidf_cosine_similarity=float(f.tfidf_cosine_similarity),
                sbert_similarity=float(f.sbert_similarity),
            )["valid"]
            for r, f in zip(hn_rows.itertuples(index=False), hn_feats.itertuples(index=False))
        )
        print(f"[{bundle_name}] hard-negative contamination check: {contaminated}/{len(hn_rows)} rejected")

    # 1. Train & tune candidate v2 strictly on train/val
    trained = train_tuned_candidate_classifier(
        X_tr, train_df["label"],
        X_va, val_df["label"],
        task_type=task_type,
        label_names=label_names,
        feature_columns=ENGINEERED_FEATURE_COLUMNS,
        random_state=random_state,
    )

    test_roles = test_df["sample_role"].tolist() if "sample_role" in test_df.columns else None
    y_test = test_df["label"].to_numpy(dtype=int)

    # 2. Evaluate candidate v2 on independent test set (at default 0.50 AND val-tuned threshold)
    cand_prob = trained["pipeline"].predict_proba(
        X_te[ENGINEERED_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    )[:, 1]
    cand_test_050 = compute_full_evaluation_metrics(y_test, cand_prob, threshold=0.50, sample_roles=test_roles)
    cand_test_tuned = compute_full_evaluation_metrics(
        y_test, cand_prob, threshold=trained["decision_threshold"], sample_roles=test_roles
    )

    # 3. Evaluate ORIGINAL production model on the EXACT SAME independent test set (read-only)
    orig_bundle = load_model_bundle(original_bundle_path)
    orig_vec = orig_bundle["tfidf_vectorizer"]
    X_te_orig = extract_pair_features(
        list(zip(test_df["text_a"], test_df["text_b"])),
        vectorizer=orig_vec,
        sbert_model_name=str(orig_bundle.get("config", {}).get("sbert_model_name", DEFAULT_SBERT_MODEL)),
    )
    orig_cols = list(orig_bundle.get("config", {}).get("feature_columns", FEATURE_COLUMNS))
    orig_prob = orig_bundle["pipeline"].predict_proba(X_te_orig[orig_cols].to_numpy(dtype=np.float64))[:, 1]
    orig_test = compute_full_evaluation_metrics(y_test, orig_prob, threshold=0.50, sample_roles=test_roles)

    # 4. Save candidate bundle separately (NEVER overwrites models/)
    save_candidate_bundle(
        candidate_dir,
        bundle_name=bundle_name,
        trained=trained,
        tfidf_vectorizer=vec,
        test_metrics=cand_test_tuned,
        training_data_source=data_source_label,
        random_state=random_state,
    )
    trained["leaderboard"].to_csv(candidate_dir / f"{bundle_name}_val_leaderboard.csv", index=False)

    comparison_rows = [
        {"classifier": task_name, "version": "v1_original_prod", "model_type": orig_bundle["config"].get("model_type"), **orig_test},
        {"classifier": task_name, "version": "v2_candidate_thr_0.50", "model_type": trained["model_type"], **cand_test_050},
        {"classifier": task_name, "version": "v2_candidate_val_tuned", "model_type": trained["model_type"], **cand_test_tuned},
    ]
    meta = {
        "bundle_name": bundle_name,
        "best_model_type": trained["model_type"],
        "best_hyperparameters": trained["params"],
        "val_tuned_threshold": trained["decision_threshold"],
        "leakage_checks": leak,
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "val_metrics_tuned": trained["val_tuned_metrics"],
        "orig_test": orig_test,
        "cand_test_050": cand_test_050,
        "cand_test_tuned": cand_test_tuned,
    }
    return comparison_rows, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain & evaluate PlagiSense AI classifiers.")
    parser.add_argument("--mode", choices=("real", "diagnostic"), default="real")
    parser.add_argument("--candidate-dir", default="models/candidates/v2")
    parser.add_argument("--backup-dir", default="models/backups/v1_original")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    # Step 1: Preserve original production models before doing anything
    backup_info = backup_production_models("models", args.backup_dir)
    print(f"Production backup verified: {backup_info['file_count']} files -> {args.backup_dir}")

    candidate_dir = Path(args.candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "real":
        try:
            plag_df = pd.concat(
                [
                    read_verified_csv("datasets/processed/plagiarism_train.csv"),
                    read_verified_csv("datasets/processed/plagiarism_val.csv"),
                    read_verified_csv("datasets/test/plagiarism_test.csv"),
                ],
                ignore_index=True,
            )
            para_df = pd.concat(
                [
                    read_verified_csv("datasets/processed/mrpc_train.csv"),
                    read_verified_csv("datasets/processed/mrpc_val.csv"),
                    read_verified_csv("datasets/test/mrpc_test.csv"),
                ],
                ignore_index=True,
            )
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        plag_group_col = "group_id"
        para_group_col = "group_id"
        data_source_plag = "pan_pc_11_materialized"
        data_source_para = "mrpc_materialized"
    else:
        plag_df = _build_diagnostic_plagiarism_splits()
        para_df = _build_diagnostic_paraphrase_splits(plag_df)
        plag_group_col = "topic"
        para_group_col = "topic"
        data_source_plag = "diagnostic_topic_disjoint_suite_pending_lfs_pull"
        data_source_para = "diagnostic_topic_disjoint_suite_pending_lfs_pull"

    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "mode": args.mode,
        "random_state": args.seed,
        "backup": backup_info,
    }

    for kwargs in (
        dict(
            task_name="plagiarism_classifier",
            bundle_name="plagiarism_classifier",
            task_type="plagiarism_detection",
            label_names=("non_plagiarism", "plagiarism"),
            df=plag_df,
            group_col=plag_group_col,
            original_bundle_path=Path("models/plagiarism_classifier_bundle.joblib"),
            candidate_dir=candidate_dir,
            data_source_label=data_source_plag,
            random_state=args.seed,
        ),
        dict(
            task_name="paraphrase_classifier",
            bundle_name="paraphrase_classifier",
            task_type="paraphrase_identification",
            label_names=("non_paraphrase", "paraphrase"),
            df=para_df,
            group_col=para_group_col,
            original_bundle_path=Path("models/paraphrase_classifier_bundle.joblib"),
            candidate_dir=candidate_dir,
            data_source_label=data_source_para,
            random_state=args.seed,
        ),
    ):
        rows, meta = _evaluate_task(**kwargs)
        all_rows.extend(rows)
        details[kwargs["bundle_name"]] = meta

    comp_df = pd.DataFrame(all_rows)
    comp_path = ROOT / "reports" / "retrained_classifiers_comparison.csv"
    details_path = ROOT / "reports" / "retrained_classifiers_details.json"
    comp_df.to_csv(comp_path, index=False)
    details_path.write_text(json.dumps(details, indent=2), encoding="utf-8")

    print("\n=== INDEPENDENT TEST COMPARISON (ORIGINAL v1 vs CANDIDATE v2) ===")
    cols = [
        "classifier", "version", "model_type", "threshold",
        "accuracy", "precision", "recall", "f1", "macro_f1",
        "fpr", "fnr", "hard_neg_fpr", "tn", "fp", "fn", "tp",
    ]
    show = [c for c in cols if c in comp_df.columns]
    print(comp_df[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
