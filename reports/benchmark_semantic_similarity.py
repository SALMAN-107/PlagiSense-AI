"""Benchmark comparing OLD vs IMPROVED Sentence-BERT semantic similarity handling.

Measures on identical test pairs across:
- exact_copy
- paraphrase (light / moderate / heavy)
- semantically_related (same topic, different meaning)
- unrelated
- empty_and_punct
- short_passages
- long_embedded_copy (short query buried past token 256 in a long document)
- long_shared_tail (two long documents sharing a paragraph past token 256)
- long_unrelated (two unrelated long documents)

Reports:
- Similarity score distributions (min, median, mean, std, max)
- Precision, Recall, and F1 (at threshold 0.65, plus 0.50 and 0.60)
- Processing time (uncached vs cached repeat pass)
- Memory consumption (tracemalloc peak and current MiB)
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    _clean_for_similarity,
    calculate_batch_semantic_similarity,
    clear_embedding_cache,
    get_embedding_cache_stats,
    load_sbert_model,
)


def _old_batch_similarity(
    texts_a: list[str],
    texts_b: list[str],
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
) -> np.ndarray:
    """Faithful reproduction of the original uncached, unchunked implementation."""
    model = load_sbert_model(model_name)
    cleaned_a = [_clean_for_similarity(t) for t in texts_a]
    cleaned_b = [_clean_for_similarity(t) for t in texts_b]
    unique_non_empty = sorted({t for t in (*cleaned_a, *cleaned_b) if t})
    if not unique_non_empty:
        return np.zeros(len(texts_a), dtype=np.float32)
    embs = np.asarray(
        model.encode(
            unique_non_empty,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    idx_map = {txt: i for i, txt in enumerate(unique_non_empty)}
    sims = np.zeros(len(texts_a), dtype=np.float32)
    for i, (ta, tb) in enumerate(zip(cleaned_a, cleaned_b)):
        if ta and tb:
            sims[i] = float(np.clip(np.dot(embs[idx_map[ta]], embs[idx_map[tb]]), -1.0, 1.0))
    return sims


def build_eval_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    def add(cat: str, a: str, b: str, label: int, scope: str = "short") -> None:
        pairs.append({"category": cat, "text_a": a, "text_b": b, "label": label, "scope": scope})

    # Exact copies (6)
    exacts = [
        "Deep neural networks extract hierarchical patterns from large labeled datasets.",
        "Rising ocean temperatures accelerate polar ice sheet melting worldwide.",
        "Central banks raise benchmark interest rates to stabilize consumer inflation.",
        "Multi-factor authentication reduces unauthorized account takeovers substantially.",
        "Coral reefs shelter marine biodiversity while buffering coastal storm waves.",
        "Targeted gene editing enzymes enable precise modification of defective DNA sequences.",
    ]
    for s in exacts:
        add("exact_copy", s, s, 1)

    # Paraphrases: light, moderate, heavy (9)
    paras = [
        (
            "Deep neural networks extract hierarchical patterns from large labeled datasets.",
            "Deep neural models pull multi-level patterns from huge annotated datasets.",
        ),
        (
            "Rising ocean temperatures accelerate polar ice sheet melting worldwide.",
            "Warming seas speed up the thawing of glaciers near the poles across the globe.",
        ),
        (
            "Central banks raise benchmark interest rates to stabilize consumer inflation.",
            "Monetary authorities increase policy rates to curb surging retail prices.",
        ),
        (
            "Multi-factor authentication reduces unauthorized account takeovers substantially.",
            "Requiring a second verification step stops hackers from hijacking user logins.",
        ),
        (
            "Coral reefs shelter marine biodiversity while buffering coastal storm waves.",
            "Living reef ecosystems house diverse sea life and blunt fierce shoreline surf.",
        ),
        (
            "Targeted gene editing enzymes enable precise modification of defective DNA sequences.",
            "Molecular scissors allow clinicians to rewrite mutated genetic code accurately.",
        ),
        (
            "A canine runs swiftly over a grassy field each morning.",
            "A dog sprints quickly across a green lawn every day.",
        ),
        (
            "Grid-scale lithium batteries store surplus solar electricity for evening dispatch.",
            "Large rechargeable banks keep midday photovoltaic power ready after sunset.",
        ),
        (
            "Formative feedback helps university students spot misconceptions before final exams.",
            "Early diagnostic comments let undergraduates correct faulty ideas ahead of tests.",
        ),
    ]
    for a, b in paras:
        add("paraphrase", a, b, 1)

    # Semantically related (same topic, different meaning) — negative (6)
    related = [
        (
            "Deep neural networks extract hierarchical patterns from large labeled datasets.",
            "Ethics committees audit AI companies for algorithmic transparency and privacy compliance.",
        ),
        (
            "Rising ocean temperatures accelerate polar ice sheet melting worldwide.",
            "Satellite altimeters calibrate ocean radar sensors to improve undersea depth charts.",
        ),
        (
            "Central banks raise benchmark interest rates to stabilize consumer inflation.",
            "Retail banks redesign contactless debit cards to attract younger checking customers.",
        ),
        (
            "Multi-factor authentication reduces unauthorized account takeovers substantially.",
            "Software engineering teams schedule agile release sprints in cloud issue trackers.",
        ),
        (
            "Coral reefs shelter marine biodiversity while buffering coastal storm waves.",
            "Maritime archaeologists excavate sunken wooden trade vessels near shallow coastal reefs.",
        ),
        (
            "Targeted gene editing enzymes enable precise modification of defective DNA sequences.",
            "Biotechnology startups lease downtown wet-lab bench space prior to investor pitches.",
        ),
    ]
    for a, b in related:
        add("semantically_related", a, b, 0)

    # Unrelated passages — negative (8)
    unrelated = [
        (
            "Deep neural networks extract hierarchical patterns from large labeled datasets.",
            "Artisan bakers knead sourdough starters overnight inside humid proofing rooms.",
        ),
        (
            "Rising ocean temperatures accelerate polar ice sheet melting worldwide.",
            "Violin makers age spruce soundboards for decades to enrich acoustic resonance.",
        ),
        (
            "Central banks raise benchmark interest rates to stabilize consumer inflation.",
            "Mountaineers acclimatize carefully at base camps to avoid acute altitude sickness.",
        ),
        (
            "Multi-factor authentication reduces unauthorized account takeovers substantially.",
            "Beekeepers inspect wooden brood frames each spring to check honey stores.",
        ),
        (
            "Coral reefs shelter marine biodiversity while buffering coastal storm waves.",
            "Chess grandmasters analyze opposite-colored bishop endgame studies intensively.",
        ),
        (
            "Targeted gene editing enzymes enable precise modification of defective DNA sequences.",
            "Glaze chemists adjust kiln firing ramps to achieve celadon tones in stoneware.",
        ),
        (
            "A canine runs swiftly over a grassy field each morning.",
            "Quarterly corporate tax filings are due before the April deadline.",
        ),
        (
            "Formative feedback helps university students spot misconceptions before final exams.",
            "Volcanologists measure sulfur dioxide plumes above dormant calderas using spectrometers.",
        ),
    ]
    for a, b in unrelated:
        add("unrelated", a, b, 0)

    # Empty / whitespace / punctuation-only — negative (4)
    add("empty_and_punct", "", "", 0)
    add("empty_and_punct", "   ", "Valid sentence about economics.", 0)
    add("empty_and_punct", "!!!", "...", 0)
    add("empty_and_punct", "---", "???", 0)

    # Short passages (1–3 words) (4: 2 positive exact/synonym, 2 negative unrelated)
    add("short_passages", "Photosynthesis", "Photosynthesis", 1)
    add("short_passages", "Neural networks", "Neural network", 1)
    add("short_passages", "Photosynthesis", "Mortgage rates", 0)
    add("short_passages", "AI", "Pasta", 0)

    # Long document cases (>270 words of DISTINCT sentences — past all-MiniLM-L6-v2's 256 token limit!)
    filler_masonry = " ".join(
        f"Survey record {i} documents medieval limestone cathedral masonry, mortar joints, and timber vault restoration."
        for i in range(22)
    )
    filler_fishing = " ".join(
        f"Maritime log {i} tracks commercial fishing trawlers navigating seasonal currents across cold northern fjords."
        for i in range(22)
    )
    filler_orchard = " ".join(
        f"Agronomy note {i} outlines winter pruning schedules and soil drainage practices for heritage apple orchards."
        for i in range(22)
    )

    long_targets = [
        "Deep neural networks accurately classify medical radiology scans for early diagnosis.",
        "Grid-scale lithium batteries preserve midday solar electricity for evening dispatch.",
        "Widespread childhood vaccination dramatically lowers preventable respiratory hospitalizations.",
    ]
    for tgt in long_targets:
        add("long_embedded_copy", tgt, f"{filler_masonry} {tgt}", 1, scope="long")
        add("long_shared_tail", f"{filler_masonry} {tgt}", f"{filler_fishing} {tgt}", 1, scope="long")

    # Long unrelated pairs (3)
    add("long_unrelated", filler_masonry, filler_fishing, 0, scope="long")
    add("long_unrelated", filler_masonry, filler_orchard, 0, scope="long")
    add("long_unrelated", filler_fishing, filler_orchard, 0, scope="long")

    return pairs


def _binary_metrics(y_true: np.ndarray, sims: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (sims >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    pairs = build_eval_pairs()
    texts_a = [p["text_a"] for p in pairs]
    texts_b = [p["text_b"] for p in pairs]
    y_true = np.array([p["label"] for p in pairs], dtype=int)
    categories = [p["category"] for p in pairs]
    scopes = np.array([p["scope"] for p in pairs])

    print(f"Total benchmark pairs: {len(pairs)} (pos={int(y_true.sum())}, neg={int((1-y_true).sum())})")
    print("Warming Sentence-BERT model...")
    _ = load_sbert_model(DEFAULT_SBERT_MODEL)
    clear_embedding_cache()

    # 1. OLD implementation (run twice to measure uncached repeat cost + memory)
    tracemalloc.start()
    t0 = time.perf_counter()
    old_sims_1 = _old_batch_similarity(texts_a, texts_b)
    old_t1 = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    old_sims_2 = _old_batch_similarity(texts_a, texts_b)
    old_t2 = (time.perf_counter() - t1) * 1000.0
    old_cur_mem, old_peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del old_sims_2

    # 2. IMPROVED implementation (auto chunking + cache)
    clear_embedding_cache()
    tracemalloc.start()
    t0 = time.perf_counter()
    imp_sims_1 = calculate_batch_semantic_similarity(
        texts_a, texts_b, long_text_strategy="auto", use_cache=True
    )
    imp_t1 = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    imp_sims_2 = calculate_batch_semantic_similarity(
        texts_a, texts_b, long_text_strategy="auto", use_cache=True
    )
    imp_t2 = (time.perf_counter() - t1) * 1000.0
    imp_cur_mem, imp_peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cache_stats = get_embedding_cache_stats()
    del imp_sims_2

    # 3. IMPROVED (mean pooling strategy for comparison on long docs)
    imp_mean_sims = calculate_batch_semantic_similarity(
        texts_a, texts_b, long_text_strategy="mean", use_cache=True
    )

    df = pd.DataFrame(
        {
            "category": categories,
            "scope": scopes,
            "label": y_true,
            "old_sim": np.round(old_sims_1, 4),
            "improved_auto_sim": np.round(imp_sims_1, 4),
            "improved_mean_sim": np.round(imp_mean_sims, 4),
        }
    )

    dist = (
        df.groupby("category", sort=False)
        .agg(
            n=("label", "count"),
            old_min=("old_sim", "min"),
            old_med=("old_sim", "median"),
            old_mean=("old_sim", "mean"),
            old_max=("old_sim", "max"),
            new_min=("improved_auto_sim", "min"),
            new_med=("improved_auto_sim", "median"),
            new_mean=("improved_auto_sim", "mean"),
            new_max=("improved_auto_sim", "max"),
            mean_pool_avg=("improved_mean_sim", "mean"),
        )
        .round(4)
        .reset_index()
    )

    metric_rows = []
    for thr in (0.50, 0.60, 0.65):
        for label, arr in (
            ("OLD (uncached, truncated)", old_sims_1),
            ("IMPROVED (auto chunk + cache)", imp_sims_1),
            ("IMPROVED (mean pool + cache)", imp_mean_sims),
        ):
            m = _binary_metrics(y_true, arr, thr)
            m.update({"system": label, "scope": "all", "threshold": thr})
            metric_rows.append(m)
        for label, arr in (
            ("OLD (uncached, truncated)", old_sims_1),
            ("IMPROVED (auto chunk + cache)", imp_sims_1),
        ):
            mask = scopes == "long"
            m = _binary_metrics(y_true[mask], arr[mask], thr)
            m.update({"system": label, "scope": "long_only", "threshold": thr})
            metric_rows.append(m)

    metrics_df = pd.DataFrame(metric_rows)

    perf_df = pd.DataFrame(
        [
            {
                "system": "OLD (uncached, truncated)",
                "pass1_ms": round(old_t1, 2),
                "pass2_repeat_ms": round(old_t2, 2),
                "repeat_speedup_x": round(old_t1 / max(old_t2, 1e-6), 2),
                "current_mem_mib": round(old_cur_mem / (1024 * 1024), 3),
                "peak_mem_mib": round(old_peak_mem / (1024 * 1024), 3),
            },
            {
                "system": "IMPROVED (auto chunk + cache)",
                "pass1_ms": round(imp_t1, 2),
                "pass2_repeat_ms": round(imp_t2, 2),
                "repeat_speedup_x": round(old_t2 / max(imp_t2, 1e-6), 1),
                "current_mem_mib": round(imp_cur_mem / (1024 * 1024), 3),
                "peak_mem_mib": round(imp_peak_mem / (1024 * 1024), 3),
            },
        ]
    )

    dist.to_csv(ROOT / "reports" / "semantic_benchmark_distributions.csv", index=False)
    metrics_df.to_csv(ROOT / "reports" / "semantic_benchmark_metrics.csv", index=False)
    perf_df.to_csv(ROOT / "reports" / "semantic_benchmark_performance.csv", index=False)

    print("\n=== SIMILARITY SCORE DISTRIBUTIONS ===")
    print(dist.to_string(index=False))
    print("\n=== PRECISION / RECALL / F1 ===")
    print(metrics_df.to_string(index=False))
    print("\n=== TIME & MEMORY ===")
    print(perf_df.to_string(index=False))
    print("\nCache stats after pass 2:", cache_stats)


if __name__ == "__main__":
    main()
