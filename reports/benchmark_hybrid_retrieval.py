"""Benchmark comparing legacy MinHash/LSH retrieval vs hybrid retrieval.

Measures on identical test data (including >250 reference passages so legacy LSH
does not fall back to exhaustive scanning):
- Candidate retrieval Recall@k (k=1, 5, 10, 40)
- Candidate reduction ratio (1 - avg_candidates / N_corpus)
- Average retrieval time (ms/query, warm cached index)
- Number of retrieved candidates (avg, min, max)

Broken down across all 6 required scenario types:
1. Exact copied passage
2. Lightly rewritten passage
3. Moderately paraphrased passage
4. Heavily paraphrased passage (including cases where LSH hits unrelated noise!)
5. Unrelated passage (no relevant target)
6. Same topic but different meaning
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integration import (
    HybridRetrievalConfig,
    _candidate_ids_legacy,
    build_hybrid_retrieval_index,
    clear_retrieval_cache,
    retrieve_hybrid_candidates,
)
from src.minhash_lsh import build_lsh_index
from src.semantic_detection import generate_embeddings

# ---------------------------------------------------------------------------
# Deterministic, multi-domain labeled benchmark dataset (10 topics)
# ---------------------------------------------------------------------------

TARGETS: dict[str, str] = {
    "ml": (
        "Deep neural networks extract hierarchical patterns from large labeled datasets "
        "to perform automated image classification accurately."
    ),
    "climate": (
        "Rising ocean temperatures accelerate polar ice sheet melting and contribute "
        "to long-term coastal sea level rise worldwide."
    ),
    "energy": (
        "Grid-scale lithium battery installations store surplus solar electricity "
        "generated at noon for reliable evening dispatch."
    ),
    "health": (
        "Widespread childhood vaccination programs dramatically reduce hospitalization "
        "rates caused by preventable infectious respiratory diseases."
    ),
    "econ": (
        "Central banks raise benchmark interest rates to cool excessive consumer demand "
        "and bring elevated inflation back toward target levels."
    ),
    "cyber": (
        "Multi-factor authentication substantially reduces unauthorized account takeovers "
        "even when user passwords are exposed in external breaches."
    ),
    "edu": (
        "Formative feedback delivered promptly during coursework helps university students "
        "identify conceptual misconceptions before final examinations."
    ),
    "ocean": (
        "Coral reefs shelter extraordinary marine biodiversity while naturally buffering "
        "coastal communities against destructive wave energy during storms."
    ),
    "genetics": (
        "Targeted gene editing enzymes enable precise modification of defective DNA "
        "sequences implicated in inherited monogenic blood disorders."
    ),
    "transit": (
        "Expanding dedicated bus rapid transit corridors decreases peak-hour traffic "
        "congestion and lowers per-passenger carbon emissions in metropolitan regions."
    ),
}

# Same-topic, different-meaning passages sharing domain vocabulary with TARGETS
SAME_TOPIC_DIFF_MEANING: dict[str, str] = {
    "ml": (
        "Ethics review boards audit neural networks and datasets for algorithmic bias, "
        "transparency, and legal accountability across public agencies."
    ),
    "climate": (
        "Satellite altimetry missions calibrate ocean surface sensors every decade "
        "to improve bathymetric chart resolution along continental shelves."
    ),
    "energy": (
        "Mining companies negotiate export tariffs for lithium and cobalt shipments "
        "transported through maritime shipping lanes in South America."
    ),
    "health": (
        "Hospital procurement offices track cold-chain refrigeration maintenance budgets "
        "and warehouse inventory schedules for annual clinic audits."
    ),
    "econ": (
        "Commercial banks redesign mobile checking interfaces and contactless debit cards "
        "to attract younger retail customers during quarterly campaigns."
    ),
    "cyber": (
        "Software engineering teams schedule quarterly release sprints and migrate legacy "
        "issue trackers to cloud workspaces for faster documentation reviews."
    ),
    "edu": (
        "University facilities departments renovate dormitory HVAC equipment and expand "
        "bicycle storage racks across residential campuses before autumn orientation."
    ),
    "ocean": (
        "Maritime archaeologists map sunken wooden shipwrecks near shallow coastal reefs "
        "to recover trade amphorae and historical navigation instruments."
    ),
    "genetics": (
        "Biotechnology startups lease wet-lab bench space in metropolitan innovation districts "
        "and file intellectual property disclosures prior to investor meetings."
    ),
    "transit": (
        "Municipal art commissions install mosaic murals and recessed LED lighting inside "
        "newly refurbished downtown transit terminals to celebrate local heritage."
    ),
}

# Generic academic-boilerplate noise passages designed so LSH can produce spurious hits
NOISE_TEMPLATES = [
    "In the current study, researchers examine archival municipal records from {i} regarding seasonal library attendance.",
    "As a result of recent surveys, panel members documented historical pottery kiln fragments found at site {i}.",
    "On the other hand, classical orchestral composers of period {i} favored chamber ensembles featuring woodwind solos.",
    "Studies have shown that regional railway timetables from district {i} prioritized freight grain transport during autumn.",
    "In this paper, botanists catalog dried herbarium leaf specimens collected along alpine trail section {i}.",
    "According to recent findings, medieval stone masons in province {i} reinforced cathedral arches with iron tie rods.",
    "For this reason, culinary historians transcribe nineteenth-century pastry recipes archived inside folio volume {i}.",
    "Over the past decade, amateur astronomers recorded lunar crater shadows using refractor telescopes in observatory {i}.",
    "With respect to these results, cartographers updated topographic contour intervals across canyon quadrangle {i}.",
    "In addition to previous work, textile curators preserve handwoven wool tapestries stored inside climate vault {i}.",
]


def build_benchmark_data() -> tuple[dict[str, str], list[dict[str, Any]]]:
    passages: dict[str, str] = {}
    for topic, text in TARGETS.items():
        passages[f"target_{topic}"] = text
    for topic, text in SAME_TOPIC_DIFF_MEANING.items():
        passages[f"same_topic_{topic}"] = text

    # 300 unrelated filler/boilerplate passages (total = 320 > 200 exhaustive threshold)
    for i in range(300):
        tmpl = NOISE_TEMPLATES[i % len(NOISE_TEMPLATES)]
        passages[f"noise_{i:03d}"] = tmpl.format(i=i)

    # Short edge-case passages in the reference corpus
    passages["short_ref_1"] = "Photosynthesis"
    passages["empty_ref_1"] = "   "

    queries: list[dict[str, Any]] = []

    # 1. Exact copied passages (10)
    for topic, text in TARGETS.items():
        queries.append(
            {
                "id": f"exact_{topic}",
                "category": "exact_copy",
                "text": text,
                "target": f"target_{topic}",
            }
        )

    # 2. Lightly rewritten passages (10)
    light_rewrites = {
        "ml": "Deep neural networks extract hierarchical patterns from huge labeled datasets to conduct automated image classification reliably.",
        "climate": "Warming ocean temperatures speed up polar ice sheet melting and drive long-term coastal sea level rise globally.",
        "energy": "Utility-scale lithium battery systems store excess solar electricity produced at midday for dependable evening dispatch.",
        "health": "Broad childhood vaccination campaigns substantially lower hospitalization rates caused by preventable infectious respiratory illnesses.",
        "econ": "Central banks increase benchmark interest rates to dampen excessive consumer demand and steer elevated inflation back toward target goals.",
        "cyber": "Multi-factor authentication greatly lowers unauthorized account takeovers even if user passwords leak in external breaches.",
        "edu": "Timely formative feedback given during coursework helps university learners spot conceptual misconceptions prior to final exams.",
        "ocean": "Coral reefs support remarkable marine biodiversity while naturally shielding coastal towns from destructive wave energy in storms.",
        "genetics": "Targeted gene editing enzymes allow exact alteration of faulty DNA sequences involved in inherited monogenic blood disorders.",
        "transit": "Growing dedicated bus rapid transit corridors cuts peak-hour traffic congestion and reduces per-passenger carbon emissions in cities.",
    }
    for topic, text in light_rewrites.items():
        queries.append(
            {
                "id": f"light_{topic}",
                "category": "light_rewrite",
                "text": text,
                "target": f"target_{topic}",
            }
        )

    # 3. Moderately paraphrased passages (10)
    moderate_paraphrases = {
        "ml": "Layered computational architectures learn multi-level representations from annotated image corpora to classify photographs automatically with strong precision.",
        "climate": "As seawater grows warmer, glaciers in the polar regions thaw faster and push shorelines upward across the globe.",
        "energy": "Large battery banks capture daytime photovoltaic power so electric grids can supply steady output after sunset.",
        "health": "Routine immunization of children sharply cuts severe hospital admissions linked to contagious airway infections that vaccines prevent.",
        "econ": "To curb surging prices and slow rapid spending, monetary authorities tighten policy rates until inflation approaches official objectives.",
        "cyber": "Requiring an extra verification step stops intruders from hijacking logins despite stolen credentials appearing in third-party leaks.",
        "edu": "When instructors give rapid diagnostic comments mid-semester, students correct flawed understandings well ahead of end-of-term assessments.",
        "ocean": "Reef ecosystems host diverse sea life and act as natural barriers that absorb violent surf threatening shoreline neighborhoods.",
        "genetics": "Precision molecular scissors let clinicians rewrite mutated genetic code responsible for hereditary single-gene blood conditions.",
        "transit": "Building exclusive fast-lane bus routes eases rush-hour road bottlenecks and trims greenhouse gas output per commuter.",
    }
    for topic, text in moderate_paraphrases.items():
        queries.append(
            {
                "id": f"moderate_{topic}",
                "category": "moderate_paraphrase",
                "text": text,
                "target": f"target_{topic}",
            }
        )

    # 4. Heavily paraphrased passages (10) — include generic bigrams like
    # "In the current study," / "As a result of" that trigger spurious LSH noise hits!
    heavy_paraphrases = {
        "ml": "In the current study, computers trained on tagged pictures discover layered clues enabling automatic visual sorting.",
        "climate": "As a result of warmer seas, frozen polar caps shrink rapidly and oceans creep higher along shorelines.",
        "energy": "On the other hand, huge rechargeable packs keep midday sunshine power ready whenever dusk arrives on the grid.",
        "health": "Studies have shown that giving kids preventive shots stops many dangerous lung bugs from sending them to wards.",
        "econ": "In this paper, policymakers make borrowing costlier so households spend less and runaway prices calm down.",
        "cyber": "According to recent findings, a second sign-in proof keeps hackers locked out even after leaked secret phrases.",
        "edu": "For this reason, quick mid-course guidance lets undergraduates fix faulty ideas long before major tests.",
        "ocean": "Over the past decade, living reef walls house countless aquatic creatures and blunt fierce surf hitting towns.",
        "genetics": "With respect to these results, DNA tools repair tiny inherited typos behind rare blood illnesses.",
        "transit": "In addition to previous work, fast express buses running in private lanes clear jammed streets and cut commuter pollution.",
    }
    for topic, text in heavy_paraphrases.items():
        queries.append(
            {
                "id": f"heavy_{topic}",
                "category": "heavy_paraphrase",
                "text": text,
                "target": f"target_{topic}",
            }
        )

    # 5. Unrelated passages (10)
    unrelated_queries = [
        "Artisan bakers knead sourdough starters overnight in humid proofing rooms for crusty loaves.",
        "Mountaineers acclimatize carefully at intermediate base camps to avoid acute altitude sickness.",
        "Violin makers age spruce soundboards for decades to enhance acoustic warmth and resonance.",
        "Beekeepers inspect wooden brood frames during spring to monitor queen vitality and honey stores.",
        "Chess grandmasters study classical endgame studies involving opposite-colored bishops.",
        "Glaze chemists adjust kiln firing ramps to produce celadon tones in stoneware ceramics.",
        "Botanical illustrators render orchid petal venation using translucent watercolor washes.",
        "Competitive cyclists draft closely in peloton formations to reduce aerodynamic drag.",
        "Watchmakers regulate mechanical escapements by adjusting tiny balance wheel hairsprings.",
        "Volcanologists monitor sulfur dioxide plumes above dormant calderas using portable spectrometers.",
    ]
    for i, text in enumerate(unrelated_queries):
        queries.append(
            {
                "id": f"unrelated_{i}",
                "category": "unrelated",
                "text": text,
                "target": None,
            }
        )

    # 6. Same topic, different meaning (10) — no plagiarism target expected as exact match
    same_topic_queries = {
        "ml": "Independent oversight panels inspect AI training pipelines for fairness and legal disclosure requirements.",
        "climate": "Orbital radar instruments routinely measure ocean surface height to refine undersea depth maps.",
        "energy": "Exporters debate cross-border customs fees for raw battery minerals shipped across ocean routes.",
        "health": "Clinic administrators audit freezer maintenance expenses and supply warehouse logs annually.",
        "econ": "Retail lenders launch redesigned banking apps to win young depositors through promotional ads.",
        "cyber": "Developers organize sprint calendars and transfer bug tickets to hosted collaboration boards.",
        "edu": "Campus engineers upgrade residence ventilation systems and add bike shelters before fall classes.",
        "ocean": "Divers survey sunken cargo vessels near shallow reefs to retrieve ancient storage jars.",
        "genetics": "New biotech firms rent laboratory benches downtown and draft patent filings for investors.",
        "transit": "City artists decorate renovated bus stations with colorful tile murals celebrating neighborhood history.",
    }
    for topic, text in same_topic_queries.items():
        queries.append(
            {
                "id": f"same_topic_{topic}",
                "category": "same_topic_diff_meaning",
                "text": text,
                "target": None,
            }
        )

    return passages, queries


def evaluate_system(
    name: str,
    passages: dict[str, str],
    queries: list[dict[str, Any]],
    retrieve_fn,
) -> tuple[dict[str, Any], pd.DataFrame]:
    n_ref = len(passages)
    per_query: list[dict[str, Any]] = []
    for q in queries:
        t0 = time.perf_counter()
        cands = retrieve_fn(q["text"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ids = [c["passage_id"] for c in cands]
        target = q["target"]
        row = {
            "system": name,
            "query_id": q["id"],
            "category": q["category"],
            "has_target": target is not None,
            "num_candidates": len(ids),
            "unique_candidates": len(set(ids)),
            "retrieval_ms": elapsed_ms,
            "recall_at_1": int(target in ids[:1]) if target else np.nan,
            "recall_at_5": int(target in ids[:5]) if target else np.nan,
            "recall_at_10": int(target in ids[:10]) if target else np.nan,
            "recall_at_40": int(target in ids[:40]) if target else np.nan,
        }
        per_query.append(row)

    df = pd.DataFrame(per_query)
    pos = df[df["has_target"]]
    avg_cands = float(df["num_candidates"].mean())
    summary = {
        "system": name,
        "corpus_size": n_ref,
        "num_queries": len(queries),
        "positive_queries": int(len(pos)),
        "recall@1": round(float(pos["recall_at_1"].mean()), 4),
        "recall@5": round(float(pos["recall_at_5"].mean()), 4),
        "recall@10": round(float(pos["recall_at_10"].mean()), 4),
        "recall@40": round(float(pos["recall_at_40"].mean()), 4),
        "heavy_para_recall@5": round(
            float(pos[pos["category"] == "heavy_paraphrase"]["recall_at_5"].mean()), 4
        ),
        "heavy_para_recall@40": round(
            float(pos[pos["category"] == "heavy_paraphrase"]["recall_at_40"].mean()), 4
        ),
        "avg_candidates": round(avg_cands, 2),
        "min_candidates": int(df["num_candidates"].min()),
        "max_candidates": int(df["num_candidates"].max()),
        "unrelated_avg_candidates": round(
            float(df[df["category"] == "unrelated"]["num_candidates"].mean()), 2
        ),
        "same_topic_avg_candidates": round(
            float(df[df["category"] == "same_topic_diff_meaning"]["num_candidates"].mean()), 2
        ),
        "candidate_reduction_pct": round(100.0 * (1.0 - avg_cands / n_ref), 2),
        "avg_retrieval_ms": round(float(df["retrieval_ms"].mean()), 3),
        "duplicate_count": int((df["num_candidates"] - df["unique_candidates"]).sum()),
    }
    return summary, df


def main() -> None:
    clear_retrieval_cache()
    passages, queries = build_benchmark_data()
    print(f"Benchmark corpus size: {len(passages)} passages | Queries: {len(queries)}")

    # Warm Sentence-BERT model so query timing measures retrieval, not model download/init
    print("Warming Sentence-BERT model (all-MiniLM-L6-v2)...")
    _ = generate_embeddings(["Warmup sentence for timing accuracy."])

    # 1. Legacy MinHash/LSH
    legacy_idx = build_lsh_index(
        passages,
        threshold=0.2,
        num_perm=128,
        k=2,
        lowercase=True,
        strip_punctuation=True,
    )
    print(f"Legacy LSH index build time: {legacy_idx.build_time_sec*1000:.2f} ms")

    legacy_sum, legacy_df = evaluate_system(
        "Legacy MinHash/LSH",
        passages,
        queries,
        lambda text: _candidate_ids_legacy(text, passages, legacy_idx)[0],
    )

    # 2. Hybrid (Lexical only: LSH + Word N-gram + TF-IDF)
    cfg_lex = HybridRetrievalConfig(semantic_mode="off")
    idx_lex, _ = build_hybrid_retrieval_index(passages, config=cfg_lex)
    print(f"Hybrid index build time (cold): {idx_lex.build_time_sec*1000:.2f} ms")

    lex_sum, lex_df = evaluate_system(
        "Hybrid (Lexical only)",
        passages,
        queries,
        lambda text: retrieve_hybrid_candidates(text, idx_lex, config=cfg_lex)[0],
    )

    # 3. Hybrid (Adaptive: LSH + Word N-gram + TF-IDF + SBERT when appropriate)
    cfg_adaptive = HybridRetrievalConfig(semantic_mode="adaptive")
    idx_adaptive, cache_hit = build_hybrid_retrieval_index(passages, config=cfg_adaptive)
    # Pre-warm cached passage embeddings once (amortized across queries/essays)
    t_emb = time.perf_counter()
    _ = idx_adaptive.get_passage_embeddings(model_name=cfg_adaptive.semantic_model_name)
    emb_build_ms = (time.perf_counter() - t_emb) * 1000.0
    print(
        f"Hybrid Adaptive index cache_hit={cache_hit} | "
        f"One-time corpus embedding build: {emb_build_ms:.1f} ms"
    )

    adaptive_sum, adaptive_df = evaluate_system(
        "Hybrid (Adaptive + SBERT)",
        passages,
        queries,
        lambda text: retrieve_hybrid_candidates(text, idx_adaptive, config=cfg_adaptive)[0],
    )

    # 4. Hybrid (Always Semantic)
    cfg_always = HybridRetrievalConfig(semantic_mode="always")
    always_sum, always_df = evaluate_system(
        "Hybrid (Always + SBERT)",
        passages,
        queries,
        lambda text: retrieve_hybrid_candidates(text, idx_adaptive, config=cfg_always)[0],
    )

    summary_df = pd.DataFrame([legacy_sum, lex_sum, adaptive_sum, always_sum])
    all_df = pd.concat([legacy_df, lex_df, adaptive_df, always_df], ignore_index=True)

    # Per-category breakdown
    cat_df = (
        all_df.groupby(["system", "category"], as_index=False)
        .agg(
            recall_at_1=("recall_at_1", "mean"),
            recall_at_5=("recall_at_5", "mean"),
            recall_at_40=("recall_at_40", "mean"),
            avg_candidates=("num_candidates", "mean"),
            avg_ms=("retrieval_ms", "mean"),
        )
    )

    out_summary = ROOT / "reports" / "hybrid_retrieval_benchmark.csv"
    out_cat = ROOT / "reports" / "hybrid_retrieval_benchmark_by_category.csv"
    summary_df.to_csv(out_summary, index=False)
    cat_df.to_csv(out_cat, index=False)

    print("\n=== OVERALL BENCHMARK SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\n=== BY-CATEGORY BREAKDOWN ===")
    print(cat_df.round(4).to_string(index=False))

    # Print exact legacy vs adaptive stats on heavy paraphrases (did legacy return noise hits?)
    print("\n=== HEAVY PARAPHRASE LSH NOISE DIAGNOSTIC ===")
    for q in queries:
        if q["category"] == "heavy_paraphrase":
            cands, lsh_hits = _candidate_ids_legacy(q["text"], passages, legacy_idx)
            ids = {c["passage_id"] for c in cands}
            h_cands, h_stats = retrieve_hybrid_candidates(
                q["text"], idx_adaptive, config=cfg_adaptive
            )
            h_ids = [c["passage_id"] for c in h_cands]
            print(
                f"{q['id']:18s} | legacy_lsh_hits={lsh_hits:2d}, found={str(q['target'] in ids):5s} "
                f"| hybrid_rank={h_ids.index(q['target'])+1 if q['target'] in h_ids else 'MISS':4} "
                f"sem_trig={h_stats['semantic_fallback_triggered']}"
            )


if __name__ == "__main__":
    main()
