"""Controlled evaluation: Does adding hard negatives reduce FPR without hurting recall?

IMPORTANT:
- Does NOT modify or overwrite any file in `models/`, `datasets/processed/`, or `datasets/test/`.
- Trains fresh in-memory classifiers (`LogisticRegression`, `RandomForest`, `SVM`) using the
  exact `build_classifier_pipeline()` recipe from `src/classifier.py`.
- Also evaluates the existing production `models/plagiarism_classifier_bundle.joblib`
  **read-only** as a frozen baseline!
- Uses a transparent multi-domain diagnostic suite partitioned by **disjoint topic groups**
  (zero topic/document/text overlap between train and test), because the repository's
  `datasets/` CSVs are unpulled Git LFS pointers in this checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import build_classifier_pipeline, load_model_bundle
from src.hard_negative_pipeline import validate_hard_negative_pair
from src.semantic_detection import (
    FEATURE_COLUMNS,
    extract_pair_features,
    fit_tfidf_vectorizer,
)


def build_topic_grouped_suite() -> pd.DataFrame:
    """12 completely disjoint academic topics: 7 train topics, 5 held-out test topics.

    Each topic provides:
    - 4 positives: exact_copy, light_paraphrase, moderate_paraphrase, heavy_paraphrase
    - 1 easy_negative (unrelated domain)
    - 6 hard_negatives (one from each required hard-negative category!)
    Total = 12 topics * 11 pairs = 132 pairs (48 positives, 12 easy negs, 72 hard negs).
    """
    topics: list[dict[str, Any]] = [
        {
            "topic": "ml",
            "split": "train",
            "src": "Deep neural networks extract hierarchical features from large labeled datasets for accurate image classification.",
            "exact": "Deep neural networks extract hierarchical features from large labeled datasets for accurate image classification.",
            "light": "Deep neural networks pull hierarchical features from huge labeled datasets for reliable image classification.",
            "moderate": "Multi-layer artificial networks learn tiered representations from annotated image collections to classify photographs automatically.",
            "heavy": "Computers trained on thousands of tagged pictures discover stacked visual clues so they sort scenes on their own.",
            "easy_neg": "Medieval cathedral masons carved limestone gargoyles to channel rainwater away from exterior walls.",
            "hn": {
                "same_topic_different_facts": "Ethics committees audit deployed neural networks annually to ensure transparency and prevent demographic bias.",
                "shared_academic_terminology": "Bayesian inference updates prior parameter distributions across labeled datasets using posterior probability estimates.",
                "generic_textbook_definition": "Machine learning is a subfield of computer science in which systems learn patterns from statistical data.",
                "similar_vocabulary_different_meaning": "Social networks connect distant colleagues, while large labeled folders organize archival photographs manually.",
                "related_concepts_not_copied": "Data governance frameworks establish retention limits and consent tracking for enterprise training repositories.",
                "high_semantic_independent": "Convolutional classifiers process raw pixel arrays during inference after gradient-based optimization converges.",
            },
        },
        {
            "topic": "climate",
            "split": "train",
            "src": "Rising ocean temperatures accelerate polar ice sheet melting and drive long-term coastal sea level rise.",
            "exact": "Rising ocean temperatures accelerate polar ice sheet melting and drive long-term coastal sea level rise.",
            "light": "Warming ocean temperatures speed up polar ice sheet melting and cause long-term coastal sea level rise.",
            "moderate": "As marine waters grow warmer, glacial ice across the poles thaws faster and raises shorelines globally.",
            "heavy": "Warmer seas shrink frozen caps at the ends of the Earth, slowly pushing tides higher along populated coasts.",
            "easy_neg": "Classical guitarists apply careful right-hand nail shaping to achieve balanced tonal projection.",
            "hn": {
                "same_topic_different_facts": "Coastal zoning boards revise building elevation standards every decade to insure new waterfront infrastructure.",
                "shared_academic_terminology": "Paleoclimatology studies polar ice cores to reconstruct atmospheric greenhouse concentrations from ancient epochs.",
                "generic_textbook_definition": "Climate refers to the long-term statistical average of weather patterns measured across a geographic region.",
                "similar_vocabulary_different_meaning": "Rising retail demand melted inventory buffers quickly along coastal distribution centers during peak season.",
                "related_concepts_not_copied": "Satellite altimeters calibrate ocean radar instruments periodically to map deep abyssal basin topography.",
                "high_semantic_independent": "Thermal expansion of warming seawater accounts for a substantial share of observed global tide-gauge increases.",
            },
        },
        {
            "topic": "energy",
            "split": "train",
            "src": "Grid-scale lithium battery installations store surplus solar electricity at noon for dependable evening dispatch.",
            "exact": "Grid-scale lithium battery installations store surplus solar electricity at noon for dependable evening dispatch.",
            "light": "Utility-scale lithium battery systems store excess solar electricity at midday for reliable evening dispatch.",
            "moderate": "Large rechargeable storage banks capture peak daytime photovoltaic power so electric networks supply steady output after sunset.",
            "heavy": "Giant rechargeable packs hold extra midday sunshine power ready whenever dusk arrives across the power network.",
            "easy_neg": "Botanical illustrators render orchid petal venation using translucent watercolor layering techniques.",
            "hn": {
                "same_topic_different_facts": "Mining corporations negotiate raw lithium export tariffs across maritime trade routes in South America.",
                "shared_academic_terminology": "Solar irradiance depends on atmospheric clarity, latitude, and seasonal axial tilt throughout the calendar year.",
                "generic_textbook_definition": "An electrical grid is an interconnected network delivering generated electricity from stations to consumers.",
                "similar_vocabulary_different_meaning": "Evening dispatch teams organized fleet deliveries using surplus warehouse shelving before the afternoon shift.",
                "related_concepts_not_copied": "High-voltage direct current cables minimize resistive losses when transmitting offshore wind energy long distances.",
                "high_semantic_independent": "Pumped hydro reservoirs retain excess renewable generation by lifting water uphill for later turbine release.",
            },
        },
        {
            "topic": "health",
            "split": "train",
            "src": "Widespread childhood vaccination programs dramatically reduce hospitalization rates caused by preventable respiratory infections.",
            "exact": "Widespread childhood vaccination programs dramatically reduce hospitalization rates caused by preventable respiratory infections.",
            "light": "Broad childhood vaccination campaigns greatly lower hospitalization rates caused by preventable respiratory illnesses.",
            "moderate": "Routine immunization of young children sharply cuts severe hospital admissions linked to contagious airway diseases.",
            "heavy": "Giving kids regular preventive shots stops many dangerous lung bugs from sending them into hospital wards.",
            "easy_neg": "Watchmakers tune mechanical escapements by adjusting tiny hairsprings inside vintage brass movements.",
            "hn": {
                "same_topic_different_facts": "Hospital procurement departments track cold-chain refrigerator budgets and warehouse audits for clinic supply reviews.",
                "shared_academic_terminology": "Epidemiologists estimate basic reproduction numbers to forecast seasonal transmission trends across dense cities.",
                "generic_textbook_definition": "Vaccination stimulates adaptive immunity by introducing harmless antigens that train memory lymphocytes.",
                "similar_vocabulary_different_meaning": "Hospitality rates fell sharply after preventable scheduling errors delayed regional conference check-ins.",
                "related_concepts_not_copied": "Pediatric clinics monitor growth percentiles during annual wellness visits alongside developmental screenings.",
                "high_semantic_independent": "Public health agencies promote seasonal immunization drives to protect elderly patients from severe influenza complications.",
            },
        },
        {
            "topic": "econ",
            "split": "train",
            "src": "Central banks raise benchmark interest rates to cool excessive consumer demand and stabilize elevated inflation.",
            "exact": "Central banks raise benchmark interest rates to cool excessive consumer demand and stabilize elevated inflation.",
            "light": "Central banks lift benchmark interest rates to dampen strong consumer demand and steady high inflation.",
            "moderate": "Monetary authorities tighten policy borrowing costs to curb rapid household spending and guide soaring prices lower.",
            "heavy": "Financial regulators make loans pricier so shoppers slow down and runaway store prices calm back down.",
            "easy_neg": "Sourdough bakers ferment wet flour starters overnight inside warm wooden proofing chambers.",
            "hn": {
                "same_topic_different_facts": "Commercial banks redesign mobile checking interfaces and debit cards to attract younger retail depositors.",
                "shared_academic_terminology": "Fiscal policy relies on government taxation and public expenditure rather than monetary rate adjustments.",
                "generic_textbook_definition": "Inflation measures the sustained percentage increase in the general price level of goods and services over time.",
                "similar_vocabulary_different_meaning": "Benchmark tests measured tire pressure inflation and raised safety scores during consumer road trials.",
                "related_concepts_not_copied": "Exchange rate volatility affects multinational exporters hedging quarterly foreign currency receivables.",
                "high_semantic_independent": "Higher overnight lending rates typically strengthen domestic currency yields while slowing corporate capital investment.",
            },
        },
        {
            "topic": "cyber",
            "split": "train",
            "src": "Multi-factor authentication reduces unauthorized account takeovers even when user passwords leak in external breaches.",
            "exact": "Multi-factor authentication reduces unauthorized account takeovers even when user passwords leak in external breaches.",
            "light": "Multi-factor authentication lowers unauthorized account hijackings even if user passwords appear in data breaches.",
            "moderate": "Requiring a second verification proof blocks intruders from entering accounts despite stolen login credentials.",
            "heavy": "Adding an extra sign-in check locks hackers out even after someone steals your secret phrase.",
            "easy_neg": "Beekeepers inspect wooden brood frames in early spring to evaluate queen vitality and nectar stores.",
            "hn": {
                "same_topic_different_facts": "Software teams plan quarterly feature sprints and migrate legacy documentation portals to shared cloud drives.",
                "shared_academic_terminology": "Asymmetric cryptography pairs public keys with private keys to validate digital signatures safely.",
                "generic_textbook_definition": "Authentication is the security process of verifying that a user or device matches a claimed identity.",
                "similar_vocabulary_different_meaning": "Museum curators check external breaches in canvas varnish using multi-angle light inspection tools.",
                "related_concepts_not_copied": "Endpoint monitoring platforms aggregate operating system logs to investigate anomalous outbound connections.",
                "high_semantic_independent": "Hardware security tokens prevent phishing replay attacks by cryptographically binding logins to verified domain origins.",
            },
        },
        {
            "topic": "edu",
            "split": "train",
            "src": "Timely formative feedback during coursework helps university students correct conceptual misconceptions before final examinations.",
            "exact": "Timely formative feedback during coursework helps university students correct conceptual misconceptions before final examinations.",
            "light": "Prompt formative feedback in coursework helps college students fix conceptual misunderstandings before final exams.",
            "moderate": "When instructors give rapid diagnostic comments mid-term, undergraduates resolve flawed ideas ahead of end-of-semester tests.",
            "heavy": "Quick guidance partway through a class lets learners repair wrong assumptions long before the big test.",
            "easy_neg": "Stoneware potters alter kiln firing curves carefully to produce glossy celadon ceramic glazes.",
            "hn": {
                "same_topic_different_facts": "University facilities engineers upgrade dormitory ventilation equipment and install covered bicycle racks each summer.",
                "shared_academic_terminology": "Summative assessments measure cumulative learning outcomes at the conclusion of an instructional unit.",
                "generic_textbook_definition": "Pedagogy describes the theory, methodology, and classroom practice of teaching academic subjects.",
                "similar_vocabulary_different_meaning": "Acoustic feedback squealed across the final university concert while students adjusted stage microphones.",
                "related_concepts_not_copied": "Academic advising offices help freshmen balance credit loads and declare interdisciplinary degree majors.",
                "high_semantic_independent": "Frequent low-stakes quizzes improve long-term memory retention by encouraging active retrieval practice during study.",
            },
        },
        # ---------------- HELD-OUT TEST TOPICS (0% overlap with train!) ----------------
        {
            "topic": "ocean",
            "split": "test",
            "src": "Coral reefs shelter diverse marine biodiversity while buffering coastal communities against destructive storm waves.",
            "exact": "Coral reefs shelter diverse marine biodiversity while buffering coastal communities against destructive storm waves.",
            "light": "Coral reefs house rich marine biodiversity while shielding coastal towns from destructive storm waves.",
            "moderate": "Living reef ecosystems support varied ocean species and absorb fierce surf threatening shoreline neighborhoods.",
            "heavy": "Underwater reef walls protect countless sea creatures and soften violent waves slamming into coastal villages.",
            "easy_neg": "Chess grandmasters analyze opposite-colored bishop endgame studies using recursive calculation.",
            "hn": {
                "same_topic_different_facts": "Maritime archaeologists excavate sunken wooden cargo ships near shallow reefs to catalog ancient trade jars.",
                "shared_academic_terminology": "Benthic organisms inhabit ocean floor sediments where sunlight fails to penetrate deep aphotic zones.",
                "generic_textbook_definition": "An ecosystem consists of interacting living organisms exchanging energy with their physical environment.",
                "similar_vocabulary_different_meaning": "Software communities buffered destructive video frames while sheltering diverse plug-in extensions cleanly.",
                "related_concepts_not_copied": "Commercial fisheries follow seasonal quota limits established by regional marine management councils.",
                "high_semantic_independent": "Mangrove swamps stabilize muddy tropical estuaries and reduce flooding risks during intense cyclone landfalls.",
            },
        },
        {
            "topic": "genetics",
            "split": "test",
            "src": "Targeted gene editing enzymes enable precise modification of defective DNA sequences behind inherited blood disorders.",
            "exact": "Targeted gene editing enzymes enable precise modification of defective DNA sequences behind inherited blood disorders.",
            "light": "Targeted gene editing enzymes allow accurate alteration of faulty DNA sequences causing inherited blood disorders.",
            "moderate": "Precision molecular scissors let clinicians rewrite mutated genetic code responsible for hereditary blood conditions.",
            "heavy": "Microscopic DNA repair tools fix tiny inherited spelling mistakes linked to rare blood illnesses.",
            "easy_neg": "Alpine climbers acclimatize steadily at intermediate base camps to prevent acute altitude sickness.",
            "hn": {
                "same_topic_different_facts": "Biotechnology startups lease downtown laboratory benches and draft patent filings ahead of investor pitches.",
                "shared_academic_terminology": "Ribosomes translate messenger RNA triplets into folded polypeptide chains inside eukaryotic cytoplasm.",
                "generic_textbook_definition": "Deoxyribonucleic acid stores hereditary biological information within a double-helical nucleotide polymer.",
                "similar_vocabulary_different_meaning": "Film editors cut defective audio sequences during targeted post-production revisions before theatrical release.",
                "related_concepts_not_copied": "Clinical trial registries publish phase enrollment milestones and safety committee governance charters.",
                "high_semantic_independent": "Antisense oligonucleotide therapies modulate abnormal protein splicing inside patients carrying rare neuromuscular mutations.",
            },
        },
        {
            "topic": "transit",
            "split": "test",
            "src": "Dedicated bus rapid transit corridors lower peak-hour road congestion and reduce per-passenger carbon emissions.",
            "exact": "Dedicated bus rapid transit corridors lower peak-hour road congestion and reduce per-passenger carbon emissions.",
            "light": "Exclusive bus rapid transit lanes cut rush-hour traffic congestion and lower per-passenger carbon emissions.",
            "moderate": "Building fast private bus routes eases commuter bottlenecks while trimming greenhouse gas output per rider.",
            "heavy": "Express buses driving in separate lanes clear jammed city streets and shrink each traveler's exhaust footprint.",
            "easy_neg": "Violin makers season spruce soundboards for decades to enhance acoustic resonance and warmth.",
            "hn": {
                "same_topic_different_facts": "City art commissions install colorful tile murals and warm lighting inside renovated downtown transit stations.",
                "shared_academic_terminology": "Urban zoning codes allocate mixed-use residential density around pedestrian intersections and retail plazas.",
                "generic_textbook_definition": "Carbon footprint represents the total greenhouse gas emissions attributed to an activity, product, or person.",
                "similar_vocabulary_different_meaning": "Data bus lanes reduce congestion inside microprocessor corridors during peak-hour rendering workloads.",
                "related_concepts_not_copied": "Automated fare gates accept contactless smart cards and integrate weekly capped commuter passes.",
                "high_semantic_independent": "Electrified light-rail networks move dense metropolitan crowds cleanly while replacing thousands of private car trips.",
            },
        },
        {
            "topic": "agriculture",
            "split": "test",
            "src": "Precision drip irrigation delivers measured water directly to crop roots while conserving scarce groundwater reserves.",
            "exact": "Precision drip irrigation delivers measured water directly to crop roots while conserving scarce groundwater reserves.",
            "light": "Precision drip irrigation supplies controlled water straight to plant roots while saving scarce groundwater supplies.",
            "moderate": "Targeted trickle watering nourishes agricultural root zones efficiently so farms draw far less underground water.",
            "heavy": "Slow underground tubes feed drops straight to thirsty plants and avoid wasting precious well water.",
            "easy_neg": "Orchestral conductors balance brass dynamics against delicate string phrasing during symphony rehearsals.",
            "hn": {
                "same_topic_different_facts": "Grain cooperatives negotiate forward commodity contracts and maintain steel silo ventilation across harvest months.",
                "shared_academic_terminology": "Soil pH governs nutrient solubility, microbial nitrogen fixation, and root mineral absorption across farmland.",
                "generic_textbook_definition": "Agronomy is the applied science of managing soil fertility, crop rotation, and sustainable food production.",
                "similar_vocabulary_different_meaning": "Dental technicians delivered measured drip rinses while conserving sterile saline reserves during root procedures.",
                "related_concepts_not_copied": "Weather stations log barometric pressure shifts and wind gusts to schedule orchard frost protection.",
                "high_semantic_independent": "Mulching field surfaces curtails evaporative moisture loss and preserves upper topsoil structure during arid summers.",
            },
        },
        {
            "topic": "astronomy",
            "split": "test",
            "src": "Infrared space telescopes detect faint thermal light from distant exoplanet atmospheres orbiting cool stars.",
            "exact": "Infrared space telescopes detect faint thermal light from distant exoplanet atmospheres orbiting cool stars.",
            "light": "Infrared orbital telescopes capture dim heat radiation from distant exoplanet atmospheres circling cool stars.",
            "moderate": "Spaceborne heat-sensing observatories measure subtle atmospheric glow around faraway planets revolving around dim suns.",
            "heavy": "Flying cameras tuned to invisible warmth catch weak signals from skies on alien worlds.",
            "easy_neg": "Textile historians examine handwoven wool tapestries preserved inside climate-controlled museum vaults.",
            "hn": {
                "same_topic_different_facts": "Aerospace contractors test cryogenic mirror actuators inside vacuum chambers before rocket fairing assembly.",
                "shared_academic_terminology": "Radio interferometry combines signals from separated parabolic dishes to sharpen angular spatial resolution.",
                "generic_textbook_definition": "An exoplanet is any planetary body orbiting a star outside the solar system.",
                "similar_vocabulary_different_meaning": "Stage designers aimed faint infrared cameras across cool theater atmospheres to track distant performer cues.",
                "related_concepts_not_copied": "Observatory scheduling committees rank competing investigator proposals twice annually by scientific merit.",
                "high_semantic_independent": "Transit spectroscopy infers molecular absorption bands when alien worlds pass briefly across their host stars.",
            },
        },
    ]

    rows: list[dict[str, Any]] = []
    for t in topics:
        sp = t["split"]
        tp = t["topic"]
        src = t["src"]
        # 4 positive tiers
        for ptype in ("exact_copy", "light_paraphrase", "moderate_paraphrase", "heavy_paraphrase"):
            key = ptype.split("_")[0]
            rows.append(
                {
                    "topic": tp,
                    "split": sp,
                    "label": 1,
                    "sample_role": "positive",
                    "subtype": ptype,
                    "text_a": src,
                    "text_b": t[key],
                }
            )
        # 1 easy negative
        rows.append(
            {
                "topic": tp,
                "split": sp,
                "label": 0,
                "sample_role": "easy_negative",
                "subtype": "easy_unrelated",
                "text_a": src,
                "text_b": t["easy_neg"],
            }
        )
        # 6 hard negatives
        for htype, htxt in t["hn"].items():
            rows.append(
                {
                    "topic": tp,
                    "split": sp,
                    "label": 0,
                    "sample_role": "hard_negative",
                    "subtype": htype,
                    "text_a": src,
                    "text_b": htxt,
                }
            )
    return pd.DataFrame(rows)


def _eval_preds(df_test: pd.DataFrame, preds: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y = df_test["label"].to_numpy(dtype=int)
    hard_mask = df_test["sample_role"] == "hard_negative"
    easy_mask = df_test["sample_role"] == "easy_negative"
    pos_mask = df_test["sample_role"] == "positive"

    hard_fp = int(np.sum((preds == 1) & hard_mask))
    hard_n = int(np.sum(hard_mask))
    easy_fp = int(np.sum((preds == 1) & easy_mask))
    easy_n = int(np.sum(easy_mask))

    out: dict[str, Any] = {
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, probs)), 4),
        "overall_fpr": round(float(np.sum((preds == 1) & (y == 0)) / max(np.sum(y == 0), 1)), 4),
        "hard_neg_fp": hard_fp,
        "hard_neg_total": hard_n,
        "hard_neg_fpr": round(hard_fp / max(hard_n, 1), 4),
        "easy_neg_fp": easy_fp,
        "easy_neg_total": easy_n,
        "easy_neg_fpr": round(easy_fp / max(easy_n, 1), 4),
        "pos_tp": int(np.sum((preds == 1) & pos_mask)),
        "pos_total": int(np.sum(pos_mask)),
    }
    return out


def main() -> None:
    df = build_topic_grouped_suite()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Verify zero topic/text overlap across splits
    assert set(train_df["topic"]).isdisjoint(set(test_df["topic"]))
    print(
        f"Topic-disjoint suite: train={len(train_df)} pairs "
        f"(pos={(train_df['label']==1).sum()}, easy={(train_df['sample_role']=='easy_negative').sum()}, "
        f"hard={(train_df['sample_role']=='hard_negative').sum()}) | "
        f"test={len(test_df)} pairs "
        f"(pos={(test_df['label']==1).sum()}, easy={(test_df['sample_role']=='easy_negative').sum()}, "
        f"hard={(test_df['sample_role']=='hard_negative').sum()})"
    )

    # Extract real 5 features using fit-on-train-only TF-IDF + real all-MiniLM-L6-v2
    vec = fit_tfidf_vectorizer(
        list(train_df["text_a"]) + list(train_df["text_b"]),
        ngram_range=(1, 2),
    )
    X_train_all = extract_pair_features(
        list(zip(train_df["text_a"], train_df["text_b"])), vectorizer=vec
    )
    X_test_all = extract_pair_features(
        list(zip(test_df["text_a"], test_df["text_b"])), vectorizer=vec
    )

    # Validate every hard negative against our anti-contamination guard
    hn_rows = df[df["sample_role"] == "hard_negative"]
    all_feats = pd.concat([X_train_all, X_test_all], ignore_index=True)
    hn_feats = all_feats.loc[df["sample_role"] == "hard_negative"]
    rejected_hn = 0
    for row, frow in zip(hn_rows.itertuples(index=False), hn_feats.itertuples(index=False)):
        v = validate_hard_negative_pair(
            row.text_a,
            row.text_b,
            word_ngram_similarity=float(frow.word_ngram_similarity),
            tfidf_cosine_similarity=float(frow.tfidf_cosine_similarity),
            sbert_similarity=float(frow.sbert_similarity),
        )
        if not v["valid"]:
            rejected_hn += 1
            print(f"WARNING contaminated hard negative: {row.topic}/{row.subtype}: {v['reason']}")
    print(f"Hard-negative contamination audit: {rejected_hn}/{len(hn_rows)} rejected")

    # 1. Read-only evaluation of production plagiarism_classifier bundle
    prod_bundle = load_model_bundle("models/plagiarism_classifier_bundle.joblib")
    prod_vec = prod_bundle["tfidf_vectorizer"]
    X_test_prod = extract_pair_features(
        list(zip(test_df["text_a"], test_df["text_b"])), vectorizer=prod_vec
    )
    prod_pipe = prod_bundle["pipeline"]
    prod_preds = prod_pipe.predict(X_test_prod[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
    prod_probs = prod_pipe.predict_proba(X_test_prod[FEATURE_COLUMNS].to_numpy(dtype=np.float64))[:, 1]
    summary_rows: list[dict[str, Any]] = []
    subtype_rows: list[dict[str, Any]] = []

    prod_metrics = _eval_preds(test_df, prod_preds, prod_probs)
    prod_metrics.update({"model": "production_logreg_frozen", "regime": "production_bundle"})
    summary_rows.append(prod_metrics)

    # 2. Controlled comparison: Easy-Only vs Hard-Negative-Augmented (in-memory only!)
    easy_train_mask = train_df["sample_role"].isin(["positive", "easy_negative"])
    full_train_mask = pd.Series([True] * len(train_df))

    for mtype in ("logistic_regression", "random_forest", "svm"):
        for regime, mask in (
            ("easy_negatives_only", easy_train_mask),
            ("hard_negative_augmented", full_train_mask),
        ):
            pipe = build_classifier_pipeline(mtype, random_state=42, class_weight="balanced")
            pipe.fit(
                X_train_all.loc[mask, FEATURE_COLUMNS].to_numpy(dtype=np.float64),
                train_df.loc[mask, "label"].to_numpy(dtype=int),
            )
            preds = pipe.predict(X_test_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
            probs = pipe.predict_proba(X_test_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64))[:, 1]
            m = _eval_preds(test_df, preds, probs)
            m.update({"model": mtype, "regime": regime})
            summary_rows.append(m)

            for st, grp in test_df.assign(pred=preds, prob=probs).groupby("subtype"):
                is_pos = int(grp["label"].iloc[0]) == 1
                err_rate = (
                    float((grp["pred"] == 1).mean())
                    if is_pos
                    else float((grp["pred"] == 1).mean())
                )
                subtype_rows.append(
                    {
                        "model": mtype,
                        "regime": regime,
                        "subtype": st,
                        "role": grp["sample_role"].iloc[0],
                        "n": int(len(grp)),
                        "predicted_positive_rate": round(err_rate, 4),
                        "mean_sbert_sim": round(float(X_test_all.loc[grp.index, "sbert_similarity"].mean()), 4),
                        "mean_tfidf_sim": round(float(X_test_all.loc[grp.index, "tfidf_cosine_similarity"].mean()), 4),
                    }
                )

    # 3. Hard-negative ratio sweep on Logistic Regression (0% to 100% of train hard negatives)
    rng = np.random.default_rng(42)
    base_idx = train_df.index[train_df["sample_role"].isin(["positive", "easy_negative"])].to_list()
    hn_idx = train_df.index[train_df["sample_role"] == "hard_negative"].to_list()
    rng.shuffle(hn_idx)
    sweep_rows: list[dict[str, Any]] = []
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        k = int(round(len(hn_idx) * frac))
        sel = sorted(base_idx + hn_idx[:k])
        pipe = build_classifier_pipeline("logistic_regression", random_state=42, class_weight="balanced")
        pipe.fit(
            X_train_all.loc[sel, FEATURE_COLUMNS].to_numpy(dtype=np.float64),
            train_df.loc[sel, "label"].to_numpy(dtype=int),
        )
        preds = pipe.predict(X_test_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
        probs = pipe.predict_proba(X_test_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64))[:, 1]
        m = _eval_preds(test_df, preds, probs)
        m.update({"hard_neg_fraction": frac, "train_hard_negs": k})
        sweep_rows.append(m)

    sum_df = pd.DataFrame(summary_rows)
    sub_df = pd.DataFrame(subtype_rows)
    sweep_df = pd.DataFrame(sweep_rows)

    sum_df.to_csv(ROOT / "reports" / "hard_negative_evaluation_summary.csv", index=False)
    sub_df.to_csv(ROOT / "reports" / "hard_negative_evaluation_by_subtype.csv", index=False)
    sweep_df.to_csv(ROOT / "reports" / "hard_negative_ratio_sweep.csv", index=False)

    print("\n=== SUMMARY: PRODUCTION vs EASY-ONLY vs HARD-NEGATIVE-AUGMENTED ===")
    print(sum_df.to_string(index=False))
    print("\n=== LOGISTIC REGRESSION SUBTYPE RATES (positive=recall, negative=FPR) ===")
    print(sub_df[sub_df["model"] == "logistic_regression"].to_string(index=False))
    print("\n=== HARD-NEGATIVE RATIO SWEEP (LOGISTIC REGRESSION) ===")
    print(sweep_df.to_string(index=False))


if __name__ == "__main__":
    main()
