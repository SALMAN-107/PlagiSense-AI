"""Complete independent end-to-end evaluation of PlagiSense AI.

Evaluates ALL 6 application components on a **brand-new 8-domain independent test set**
(ZERO overlap with any prior train/val/test topics) + 210 unrelated boilerplate reference
passages (total reference corpus = 226 > 200 exhaustive threshold):

1. Sentence splitting (`src.preprocessing.split_sentences`)
2. Candidate retrieval (Legacy MinHash/LSH vs Hybrid Adaptive + SBERT)
3. Semantic similarity (`all-MiniLM-L6-v2`, cached & chunk-aware)
4. Plagiarism classifier (`v1_original_prod` vs `v2_candidate`)
5. Paraphrase classifier (`v1_original_prod` vs `v2_candidate`)
6. Final application decisions (`analyze_essay()` end-to-end across Original vs Improved pipelines)

Does NOT modify production models (`models/*.joblib`) or existing datasets (`datasets/`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import load_model_bundle
from src.integration import (
    HybridRetrievalConfig,
    _candidate_ids_legacy,
    analyze_essay,
    build_hybrid_retrieval_index,
    clear_retrieval_cache,
    retrieve_hybrid_candidates,
)
from src.minhash_lsh import build_lsh_index
from src.model_training import ENGINEERED_FEATURE_COLUMNS, build_feature_matrix
from src.preprocessing import split_sentences
from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    FEATURE_COLUMNS,
    calculate_batch_semantic_similarity,
    clear_embedding_cache,
    extract_pair_features,
    generate_embeddings,
)

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Brand-new 8-domain independent test set (0% overlap with prior topics:
# ml, climate, energy, health, econ, cyber, edu, robotics, geology, linguistics,
# ocean, genetics, transit, agriculture, astronomy)
# ---------------------------------------------------------------------------

DOMAINS: list[dict[str, Any]] = [
    {
        "id": "archaeology",
        "source": "Radiocarbon dating measures residual carbon-14 decay inside ancient timber artifacts to estimate historical construction dates reliably.",
        "exact": "Radiocarbon dating measures residual carbon-14 decay inside ancient timber artifacts to estimate historical construction dates reliably.",
        "light": "Radiocarbon dating gauges remaining carbon-14 decay in ancient wood artifacts to estimate historic building dates accurately.",
        "moderate": "Scientists determine the age of old wooden relics by quantifying how much radioactive carbon isotope remains inside the fibers.",
        "heavy": "Checking leftover radioactive atoms in buried beams lets historians figure out when old structures were originally raised.",
        "original": "Olympic sprinters refine starting-block leg angles carefully to maximize explosive horizontal acceleration during race launches.",
        "hard_neg_1": "Museum conservators monitor humidity fluctuations inside climate-controlled galleries holding ancient timber artifacts.",
        "hard_neg_2": "Dendrochronology matches concentric tree-ring widths across preserved wood samples to establish regional rainfall histories.",
    },
    {
        "id": "pharmacology",
        "source": "Pharmacokinetic studies characterize how orally administered compounds undergo intestinal absorption, hepatic metabolism, and renal excretion over time.",
        "exact": "Pharmacokinetic studies characterize how orally administered compounds undergo intestinal absorption, hepatic metabolism, and renal excretion over time.",
        "light": "Pharmacokinetic analyses describe how oral drugs experience gut absorption, liver metabolism, and kidney excretion across time.",
        "moderate": "Researchers track the journey of swallowed medicines as the body absorbs them, processes them in the liver, and clears them through kidneys.",
        "heavy": "Drug labs measure how fast pills enter the bloodstream, break down in vital organs, and leave the body.",
        "original": "Jazz saxophonists practice chromatic chord substitutions daily to improvise fluidly over rapid bebop harmonic progressions.",
        "hard_neg_1": "Hospital pharmacists verify prescription dosages and counsel outpatients regarding potential evening meal timing instructions.",
        "hard_neg_2": "Pharmacodynamics investigates how active molecules bind specific cellular receptors to produce measurable therapeutic responses.",
    },
    {
        "id": "architecture",
        "source": "Passive solar building orientations maximize low winter sunlight exposure while shading glazed facades against intense summer overheating.",
        "exact": "Passive solar building orientations maximize low winter sunlight exposure while shading glazed facades against intense summer overheating.",
        "light": "Passive solar building layouts capture low winter sun rays while shading glass walls against harsh summer overheating.",
        "moderate": "Designing structures around seasonal sun angles pulls warming winter light indoors while blocking excessive midday glare during July.",
        "heavy": "Smart window placement lets chilly-season sunshine warm rooms naturally yet keeps scorching summer rays outside.",
        "original": "Origami enthusiasts fold intricate geometric tessellations from single uncut sheets of archival cotton paper.",
        "hard_neg_1": "Structural engineers inspect steel facade brackets regularly to verify wind-load resistance on tall glass towers.",
        "hard_neg_2": "Thermal mass materials such as dense concrete store daytime indoor heat and release warmth slowly after sunset.",
    },
    {
        "id": "meteorology",
        "source": "Doppler weather radars track shifting precipitation echo velocities to identify rotating mesocyclones before tornadoes reach ground level.",
        "exact": "Doppler weather radars track shifting precipitation echo velocities to identify rotating mesocyclones before tornadoes reach ground level.",
        "light": "Doppler weather radars monitor changing rain echo speeds to detect spinning mesocyclones prior to tornado touchdown.",
        "moderate": "Meteorologists spot swirling storm updrafts inside thunderstorm cores by measuring frequency shifts bouncing off falling droplets.",
        "heavy": "Spinning radio dishes catch speed changes off raindrops so forecasters warn towns before twisters drop down.",
        "original": "Ceramicists formulate iron-rich stoneware glazes carefully to produce warm speckled earth tones during reduction firings.",
        "hard_neg_1": "Aviation dispatchers review airport runway visibility ceilings and crosswind advisories before clearing scheduled departures.",
        "hard_neg_2": "Radiosonde weather balloons measure vertical temperature, pressure, and humidity profiles twice daily across atmospheric layers.",
    },
    {
        "id": "labor_econ",
        "source": "Apprenticeship training programs combine structured workplace mentorship with classroom instruction to accelerate entry into skilled technical trades.",
        "exact": "Apprenticeship training programs combine structured workplace mentorship with classroom instruction to accelerate entry into skilled technical trades.",
        "light": "Apprenticeship training schemes pair organized on-the-job coaching with classroom lessons to speed entry into skilled technical careers.",
        "moderate": "Vocational pathways blend supervised hands-on factory experience with academic lectures so newcomers qualify faster for craft jobs.",
        "heavy": "Learning alongside seasoned tradespeople while attending night classes helps young workers land hands-on careers much sooner.",
        "original": "Amateur ornithologists log migratory warbler vocalizations at dawn across forested wetlands using directional microphones.",
        "hard_neg_1": "Human resource departments benchmark regional salary bands annually to remain competitive during technical recruitment cycles.",
        "hard_neg_2": "Unemployment insurance systems provide temporary income replacement to displaced workers actively seeking new formal employment.",
    },
    {
        "id": "materials_science",
        "source": "Carbon fiber reinforced polymers exhibit exceptional strength-to-weight ratios suitable for lightweight aerospace fuselages and wind turbine blades.",
        "exact": "Carbon fiber reinforced polymers exhibit exceptional strength-to-weight ratios suitable for lightweight aerospace fuselages and wind turbine blades.",
        "light": "Carbon fiber composite polymers offer remarkable strength-to-weight ratios ideal for light aircraft bodies and turbine blades.",
        "moderate": "Matrices embedded with woven graphite strands achieve tremendous rigidity at low mass, making them favored in jet airframes and rotors.",
        "heavy": "Featherlight plastics laced with woven black threads stay stiff enough for airplane shells and giant spinning propellers.",
        "original": "Genealogists transcribe nineteenth-century parish baptism ledgers to reconstruct extended rural family migration timelines.",
        "hard_neg_1": "Metallurgists measure Rockwell hardness indentation depths across heat-treated alloy bars before machining industrial shafts.",
        "hard_neg_2": "Thermoplastic resins soften repeatedly when heated above glass transition temperatures, enabling straightforward industrial recycling molding.",
    },
    {
        "id": "neuroscience",
        "source": "Consolidation during slow-wave sleep transfers fragile short-term hippocampal memories toward durable neocortical storage networks across the brain.",
        "exact": "Consolidation during slow-wave sleep transfers fragile short-term hippocampal memories toward durable neocortical storage networks across the brain.",
        "light": "Memory consolidation during deep sleep moves fragile recent hippocampal traces into stable neocortical storage circuits across the brain.",
        "moderate": "Deep slumber stabilizes newly formed recollections by replaying neural patterns from the hippocampus out to outer cortical regions.",
        "heavy": "Heavy nighttime rest shifts fresh temporary memories into permanent long-term filing areas inside the cerebral cortex.",
        "original": "Calligraphers grind solid pine-soot ink sticks against wet slate stones to achieve smooth brush opacity.",
        "hard_neg_1": "Sleep clinics record overnight breathing rates and pulse oximetry trends to screen patients for obstructive apnea.",
        "hard_neg_2": "Long-term potentiation strengthens excitatory synaptic transmission efficiency following persistent high-frequency presynaptic stimulation.",
    },
    {
        "id": "freshwater_ecology",
        "source": "Riparian buffer vegetation stabilizes eroding riverbank soils while filtering excess agricultural nitrogen runoff before it enters streams.",
        "exact": "Riparian buffer vegetation stabilizes eroding riverbank soils while filtering excess agricultural nitrogen runoff before it enters streams.",
        "light": "Streamside buffer plants anchor eroding riverbank soil while trapping surplus farm nitrogen runoff prior to entering waterways.",
        "moderate": "Shrubs and roots lining river edges prevent bank collapse and absorb surplus fertilizer nutrients before they pollute flowing water.",
        "heavy": "Thick belts of trees beside creeks hold muddy edges together and soak up leftover crop chemicals before contamination.",
        "original": "Bookbinders stitch folded archival signatures with waxed linen thread to construct durable lay-flat reference volumes.",
        "hard_neg_1": "Hydrologists gauge seasonal reservoir spillway discharge rates continuously following rapid mountain snowmelt events.",
        "hard_neg_2": "Macroinvertebrate diversity indices help watershed agencies monitor dissolved oxygen quality along rocky headwater tributaries.",
    },
]

BOILERPLATE_TEMPLATES = [
    "In the current report, reviewers document regional postal sorting schedules from district {i} during winter months.",
    "According to recent records, municipal parks departments catalog oak tree plantings along avenue segment {i}.",
    "As a result of prior audits, archive clerks index nineteenth-century shipping manifests stored inside cabinet {i}.",
    "On the other hand, classical string quartets performing during season {i} favored lively allegro finale tempos.",
    "Over the past year, botanical curators verified dried fern specimens collected near canyon trail marker {i}.",
    "Studies have shown that regional ferry timetables operating from harbor {i} adjusted departure times for tides.",
    "With respect to these records, textile conservators inspect hand-dyed wool blankets stored inside vault {i}.",
]


def build_independent_corpus_and_test_rows() -> tuple[list[dict[str, str]], dict[str, str], pd.DataFrame]:
    ref_docs: list[dict[str, str]] = []
    passages: dict[str, str] = {}
    for d in DOMAINS:
        doc_id = f"ind_src_{d['id']}"
        ref_docs.append({"id": doc_id, "filename": f"{d['id']}.txt", "content": d["source"]})
        passages[f"{doc_id}::0"] = d["source"]

    # Add 210 unrelated boilerplate reference docs (total = 218 > 200 exhaustive cutoff)
    for i in range(210):
        tmpl = BOILERPLATE_TEMPLATES[i % len(BOILERPLATE_TEMPLATES)]
        doc_id = f"ind_bg_{i:03d}"
        text = tmpl.format(i=i)
        ref_docs.append({"id": doc_id, "filename": f"bg_{i:03d}.txt", "content": text})
        passages[f"{doc_id}::0"] = text

    rows: list[dict[str, Any]] = []
    for d in DOMAINS:
        tgt_id = f"ind_src_{d['id']}::0"
        src = d["source"]
        for cat, key, label, role in (
            ("exact_plagiarism", "exact", 1, "positive"),
            ("light_paraphrasing", "light", 1, "positive"),
            ("moderate_paraphrasing", "moderate", 1, "positive"),
            ("heavy_paraphrasing", "heavy", 1, "positive"),
            ("original_writing", "original", 0, "easy_negative"),
            ("hard_negative", "hard_neg_1", 0, "hard_negative"),
            ("hard_negative", "hard_neg_2", 0, "hard_negative"),
        ):
            rows.append(
                {
                    "domain": d["id"],
                    "category": cat,
                    "role": role,
                    "label": label,
                    "target_passage_id": tgt_id if label == 1 else None,
                    "target_text": src,
                    "essay_sentence": d[key],
                }
            )
    return ref_docs, passages, pd.DataFrame(rows)


def evaluate_sentence_splitting() -> dict[str, Any]:
    cases = [
        ("Simple two sentences", "First sentence here. Second sentence follows.", ["First sentence here.", "Second sentence follows."]),
        ("Abbreviation Dr.", "Dr. Smith arrived early. She presented results.", ["Dr. Smith arrived early.", "She presented results."]),
        ("Abbreviation Prof./e.g.", "Prof. Lee used examples, e.g. trees. Models converged.", ["Prof. Lee used examples, e.g. trees.", "Models converged."]),
        ("Decimal preservation", "Accuracy reached 94.5 percent overall. Recall stayed high.", ["Accuracy reached 94.5 percent overall.", "Recall stayed high."]),
        ("Paragraph boundary", "Heading line without period\nNext paragraph sentence.", ["Heading line without period", "Next paragraph sentence."]),
        ("Lowercase next start", "First claim ended. however the second continued.", ["First claim ended.", "however the second continued."]),
        ("Initials preserved", "Author J. K. Rowling wrote fiction. Readers agreed.", ["Author J. K. Rowling wrote fiction.", "Readers agreed."]),
        ("Empty string", "", []),
        ("Null bytes cleaned", "Clean\x00sentence one. Sentence two.", ["Clean sentence one.", "Sentence two."]),
        ("Exclamation and question", "Did it work? Yes! That concludes the check.", ["Did it work?", "Yes!", "That concludes the check."]),
    ]
    passed = 0
    failures = []
    t0 = time.perf_counter()
    for name, raw, expected in cases:
        got = split_sentences(raw)
        if got == expected:
            passed += 1
        else:
            failures.append({"case": name, "expected": expected, "got": got})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "total_cases": len(cases),
        "passed": passed,
        "failed": len(failures),
        "accuracy": round(passed / len(cases), 4),
        "elapsed_ms": round(elapsed_ms, 3),
        "failures": failures,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, roles: np.ndarray | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    res: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fpr": round(fp / max(fp + tn, 1), 4),
        "fnr": round(fn / max(fn + tp, 1), 4),
        "confusion_matrix": cm.tolist(),
    }
    if roles is not None:
        hn_mask = roles == "hard_negative"
        if np.any(hn_mask):
            hn_fp = int(np.sum((y_pred == 1) & hn_mask))
            res["hard_neg_fp"] = hn_fp
            res["hard_neg_total"] = int(np.sum(hn_mask))
            res["hard_neg_fpr"] = round(hn_fp / int(np.sum(hn_mask)), 4)
    return res


def _plot_confusion_matrices(items: list[tuple[str, list[list[int]]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 3.8))
    if len(items) == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, items):
        arr = np.asarray(cm, dtype=int)
        im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=max(arr.max(), 1))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1], ["Pred Neg", "Pred Pos"])
        ax.set_yticks([0, 1], ["True Neg", "True Pos"])
        for r in range(2):
            for c in range(2):
                color = "white" if arr[r, c] > arr.max() * 0.55 else "black"
                ax.text(c, r, str(arr[r, c]), ha="center", va="center", fontsize=14, fontweight="bold", color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Independent End-to-End Test Set Confusion Matrices (n = 56)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pipeline_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["precision", "recall", "f1", "macro_f1", "retrieval_recall@1", "candidate_reduction_ratio"]
    labels = ["Precision", "Recall", "F1", "Macro F1", "Retr. R@1", "Cand. Red."]
    x = np.arange(len(metrics))
    width = 0.26
    colors = ["#7f8c8d", "#2980b9", "#27ae60"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, row in comp_df.iterrows():
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=row["pipeline"], color=colors[i % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score / Ratio")
    ax.set_title("Original vs Improved Pipeline — Independent End-to-End Metrics (n = 56)", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_semantic_distributions(test_df: pd.DataFrame, out_path: Path) -> None:
    order = [
        "exact_plagiarism",
        "light_paraphrasing",
        "moderate_paraphrasing",
        "heavy_paraphrasing",
        "hard_negative",
        "original_writing",
    ]
    data = [test_df.loc[test_df["category"] == cat, "sbert_similarity"].to_numpy() for cat in order]
    short_labels = ["Exact", "Light\nPara", "Moderate\nPara", "Heavy\nPara", "Hard\nNeg", "Original"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bp = ax.boxplot(data, tick_labels=short_labels, patch_artist=True)
    palette = ["#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#9467bd"]
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    ax.axhline(0.65, color="#333333", linestyle="--", linewidth=1, label="Paraphrase threshold (0.65)")
    ax.axhline(0.48, color="#666666", linestyle=":", linewidth=1, label="Hybrid semantic floor (0.48)")
    ax.set_ylabel("Sentence-BERT Cosine Similarity (all-MiniLM-L6-v2)")
    ax.set_title("Semantic Similarity Score Distributions Across Independent Test Categories", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_category_rates(cat_rates_df: pd.DataFrame, out_path: Path) -> None:
    order = [
        "exact_plagiarism",
        "light_paraphrasing",
        "moderate_paraphrasing",
        "heavy_paraphrasing",
        "hard_negative",
        "original_writing",
    ]
    short_labels = ["Exact\n(recall)", "Light Para\n(recall)", "Mod. Para\n(recall)", "Heavy Para\n(recall)", "Hard Neg\n(FPR ↓)", "Original\n(FPR ↓)"]
    pipelines = list(cat_rates_df["pipeline"].unique())
    x = np.arange(len(order))
    width = 0.26
    colors = ["#7f8c8d", "#2980b9", "#27ae60"]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for i, pname in enumerate(pipelines):
        sub = cat_rates_df[cat_rates_df["pipeline"] == pname].set_index("category")
        vals = [float(sub.loc[c, "flagged_rate"]) for c in order]
        ax.bar(x + (i - 1) * width, vals, width, label=pname, color=colors[i % len(colors)])
    ax.set_xticks(x, short_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Flagged Positive Rate (↑ better on Pos, ↓ better on Neg)")
    ax.set_title("Per-Category Flagged Rate: Original vs Improved Pipelines", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    clear_embedding_cache()
    clear_retrieval_cache()

    ref_docs, passages, test_df = build_independent_corpus_and_test_rows()
    essay_text = "\n".join(test_df["essay_sentence"].tolist())
    y_true = test_df["label"].to_numpy(dtype=int)
    roles = test_df["role"].to_numpy()
    print(f"Independent corpus: {len(passages)} passages | Test sentences: {len(test_df)} (pos={int(y_true.sum())}, neg={int((1-y_true).sum())})")

    # Warm SBERT once for fair timing
    _ = generate_embeddings(["Warmup sentence."])

    # 1. Sentence splitting evaluation
    split_eval = evaluate_sentence_splitting()
    print(f"1. Sentence splitting: {split_eval['passed']}/{split_eval['total_cases']} ({split_eval['accuracy']*100:.1f}%)")

    # 2. Candidate retrieval evaluation (Legacy LSH vs Hybrid Adaptive + SBERT)
    legacy_idx = build_lsh_index(passages, threshold=0.2, num_perm=128, k=2, lowercase=True, strip_punctuation=True)
    h_cfg = HybridRetrievalConfig(semantic_mode="adaptive")
    h_idx, _ = build_hybrid_retrieval_index(passages, config=h_cfg)
    _ = h_idx.get_passage_embeddings(model_name=DEFAULT_SBERT_MODEL)  # warm cached corpus embeddings

    retr_stats: dict[str, dict[str, Any]] = {}
    for name, fn in (
        ("legacy_lsh", lambda q: _candidate_ids_legacy(q, passages, legacy_idx)[0]),
        ("hybrid_adaptive", lambda q: retrieve_hybrid_candidates(q, h_idx, config=h_cfg)[0]),
    ):
        r1, r5, r40, cands_cnt, times_ms = [], [], [], [], []
        for row in test_df.itertuples(index=False):
            t0 = time.perf_counter()
            cs = fn(row.essay_sentence)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            ids = [c["passage_id"] for c in cs]
            cands_cnt.append(len(ids))
            if row.target_passage_id is not None:
                r1.append(int(row.target_passage_id in ids[:1]))
                r5.append(int(row.target_passage_id in ids[:5]))
                r40.append(int(row.target_passage_id in ids[:40]))
        avg_c = float(np.mean(cands_cnt))
        retr_stats[name] = {
            "recall@1": round(float(np.mean(r1)), 4),
            "recall@5": round(float(np.mean(r5)), 4),
            "recall@40": round(float(np.mean(r40)), 4),
            "avg_candidates": round(avg_c, 2),
            "candidate_reduction_ratio": round(1.0 - avg_c / len(passages), 4),
            "candidate_reduction_pct": round(100.0 * (1.0 - avg_c / len(passages)), 2),
            "avg_ms_per_sentence": round(float(np.mean(times_ms)), 3),
        }

    # 3. Semantic similarity distribution across all 6 categories
    sbert_sims = calculate_batch_semantic_similarity(
        test_df["essay_sentence"].tolist(),
        test_df["target_text"].tolist(),
    )
    test_df["sbert_similarity"] = np.round(sbert_sims, 4)
    sem_dist = (
        test_df.groupby("category", sort=False)["sbert_similarity"]
        .agg(["count", "min", "median", "mean", "max"])
        .round(4)
        .reset_index()
    )

    # 4 & 5. Individual classifier evaluation (v1_original vs v2_candidate on identical 56 pairs)
    v1_plag = load_model_bundle("models/plagiarism_classifier_bundle.joblib")
    v1_para = load_model_bundle("models/paraphrase_classifier_bundle.joblib")
    v2_plag = load_model_bundle("models/candidates/v2/plagiarism_classifier_bundle.joblib")
    v2_para = load_model_bundle("models/candidates/v2/paraphrase_classifier_bundle.joblib")

    clf_rows: list[dict[str, Any]] = []
    for label, bundle, is_v2 in (
        ("plagiarism_v1_prod", v1_plag, False),
        ("plagiarism_v2_candidate", v2_plag, True),
        ("paraphrase_v1_prod", v1_para, False),
        ("paraphrase_v2_candidate", v2_para, True),
    ):
        vec = bundle["tfidf_vectorizer"]
        cols = list(bundle["config"]["feature_columns"])
        thr = float(bundle["config"].get("decision_threshold", 0.50))
        if is_v2:
            X = build_feature_matrix(test_df["essay_sentence"].tolist(), test_df["target_text"].tolist(), vectorizer=vec)
        else:
            X = extract_pair_features(list(zip(test_df["essay_sentence"].tolist(), test_df["target_text"].tolist())), vectorizer=vec)
        probs = bundle["pipeline"].predict_proba(X[cols].to_numpy(dtype=np.float64))[:, 1]
        preds = (probs >= thr).astype(int)
        m = compute_metrics(y_true, preds, roles=roles)
        m.update({"model": label, "threshold": thr, "features": len(cols)})
        clf_rows.append(m)
    clf_df = pd.DataFrame(clf_rows)

    # 6. Full end-to-end application decision evaluation (`analyze_essay`)
    # NOTE: analyze_essay expects the 5-feature bundles natively; for v2 candidate we also
    # test a full-stack decision rule combining Hybrid retrieval + v2 candidate predictions.
    pipeline_rows: list[dict[str, Any]] = []
    cat_rate_rows: list[dict[str, Any]] = []
    cm_items: list[tuple[str, list[list[int]]]] = []

    for pname, use_hybrid in (
        ("Original (Legacy LSH + v1 Prod)", False),
        ("Improved (Hybrid + v1 Prod)", True),
    ):
        t0 = time.perf_counter()
        res = analyze_essay(
            essay_text,
            ref_docs,
            model_bundles={"plagiarism_classifier": v1_plag, "paraphrase_classifier": v1_para},
            use_hybrid_retrieval=use_hybrid,
            retrieval_config=h_cfg if use_hybrid else None,
            retrieval_index=h_idx if use_hybrid else None,
        )
        elapsed_sec = time.perf_counter() - t0
        preds = np.array([int(s["category"] != "no significant match") for s in res["sentences"]], dtype=int)
        m = compute_metrics(y_true, preds, roles=roles)
        r_key = "hybrid_adaptive" if use_hybrid else "legacy_lsh"
        m.update({
            "pipeline": pname,
            "retrieval_recall@1": retr_stats[r_key]["recall@1"],
            "retrieval_recall@5": retr_stats[r_key]["recall@5"],
            "candidate_reduction_ratio": retr_stats[r_key]["candidate_reduction_ratio"],
            "candidate_reduction_pct": retr_stats[r_key]["candidate_reduction_pct"],
            "avg_candidates": retr_stats[r_key]["avg_candidates"],
            "processing_time_sec": round(elapsed_sec, 3),
        })
        pipeline_rows.append(m)
        cm_items.append((pname.replace(" (", "\n("), m["confusion_matrix"]))
        for cat, grp in test_df.assign(pred=preds).groupby("category"):
            cat_rate_rows.append({"pipeline": pname, "category": cat, "flagged_rate": round(float(grp["pred"].mean()), 4)})

    # Full-stack Candidate v2 end-to-end decision: Hybrid Adaptive retrieval + v2 plagiarism/paraphrase classifiers
    t0 = time.perf_counter()
    v2_preds = []
    v2_plag_vec = v2_plag["tfidf_vectorizer"]
    v2_para_vec = v2_para["tfidf_vectorizer"]
    v2_plag_thr = float(v2_plag["config"].get("decision_threshold", 0.515))
    v2_para_thr = float(v2_para["config"].get("decision_threshold", 0.515))
    for row in test_df.itertuples(index=False):
        cands, _ = retrieve_hybrid_candidates(row.essay_sentence, h_idx, config=h_cfg)
        if not cands:
            v2_preds.append(0)
            continue
        top_texts = [passages[c["passage_id"]] for c in cands]
        q_list = [row.essay_sentence] * len(top_texts)
        Xp = build_feature_matrix(q_list, top_texts, vectorizer=v2_plag_vec)
        Xr = build_feature_matrix(q_list, top_texts, vectorizer=v2_para_vec)
        p_plag = v2_plag["pipeline"].predict_proba(Xp[ENGINEERED_FEATURE_COLUMNS].to_numpy(dtype=np.float64))[:, 1]
        p_para = v2_para["pipeline"].predict_proba(Xr[ENGINEERED_FEATURE_COLUMNS].to_numpy(dtype=np.float64))[:, 1]
        flagged = bool(np.any((p_plag >= v2_plag_thr) | (p_para >= v2_para_thr)))
        v2_preds.append(int(flagged))
    v2_elapsed = time.perf_counter() - t0
    v2_arr = np.asarray(v2_preds, dtype=int)
    m_v2 = compute_metrics(y_true, v2_arr, roles=roles)
    v2_name = "Improved (Hybrid + v2 Cand.)"
    m_v2.update({
        "pipeline": v2_name,
        "retrieval_recall@1": retr_stats["hybrid_adaptive"]["recall@1"],
        "retrieval_recall@5": retr_stats["hybrid_adaptive"]["recall@5"],
        "candidate_reduction_ratio": retr_stats["hybrid_adaptive"]["candidate_reduction_ratio"],
        "candidate_reduction_pct": retr_stats["hybrid_adaptive"]["candidate_reduction_pct"],
        "avg_candidates": retr_stats["hybrid_adaptive"]["avg_candidates"],
        "processing_time_sec": round(v2_elapsed, 3),
    })
    pipeline_rows.append(m_v2)
    cm_items.append((v2_name.replace(" (", "\n("), m_v2["confusion_matrix"]))
    for cat, grp in test_df.assign(pred=v2_arr).groupby("category"):
        cat_rate_rows.append({"pipeline": v2_name, "category": cat, "flagged_rate": round(float(grp["pred"].mean()), 4)})

    pipe_df = pd.DataFrame(pipeline_rows)
    cat_rates_df = pd.DataFrame(cat_rate_rows)

    # Save CSV/JSON artifacts
    pipe_df.to_csv(ROOT / "reports" / "independent_eval_pipelines.csv", index=False)
    clf_df.to_csv(ROOT / "reports" / "independent_eval_classifiers.csv", index=False)
    sem_dist.to_csv(ROOT / "reports" / "independent_eval_semantic_distributions.csv", index=False)
    cat_rates_df.to_csv(ROOT / "reports" / "independent_eval_category_rates.csv", index=False)
    summary = {
        "corpus_size": len(passages),
        "test_sentences": int(len(test_df)),
        "positives": int(y_true.sum()),
        "negatives": int((1 - y_true).sum()),
        "sentence_splitting": split_eval,
        "retrieval": retr_stats,
        "semantic_distributions": sem_dist.to_dict(orient="records"),
        "classifiers": clf_rows,
        "pipelines": pipeline_rows,
    }
    (ROOT / "reports" / "independent_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save visualizations
    _plot_confusion_matrices(cm_items, FIG_DIR / "eval_confusion_matrices.png")
    _plot_pipeline_comparison(pipe_df, FIG_DIR / "eval_pipeline_comparison.png")
    _plot_semantic_distributions(test_df, FIG_DIR / "eval_semantic_distributions.png")
    _plot_category_rates(cat_rates_df, FIG_DIR / "eval_category_recall_and_fpr.png")

    print("\n=== RETRIEVAL ===")
    print(pd.DataFrame(retr_stats).T.to_string())
    print("\n=== SEMANTIC DISTRIBUTIONS ===")
    print(sem_dist.to_string(index=False))
    print("\n=== CLASSIFIERS (INDEPENDENT 56 PAIRS) ===")
    print(clf_df[["model", "threshold", "accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "fpr", "fnr", "hard_neg_fpr", "tn", "fp", "fn", "tp"]].to_string(index=False))
    print("\n=== END-TO-END PIPELINES ===")
    print(pipe_df[["pipeline", "accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "fp", "fn", "fpr", "fnr", "hard_neg_fpr", "retrieval_recall@1", "candidate_reduction_pct", "processing_time_sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
