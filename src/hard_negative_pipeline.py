"""Hard-negative curation, validation, mining, and leak-free evaluation utilities.

Purpose:
Reduce false plagiarism flags caused by semantically similar yet independently written
academic text while avoiding unreliable labels and never overwriting production models
or existing datasets.

Design invariants:
1. Never label ambiguous/rejected crowdsourced rows (e.g., Webis-CPC-11 `No`) as hard negatives.
2. Never allow near-verbatim or exact-copied pairs into negative pools: every candidate
   negative is checked against exact-match, word n-gram, and TF-IDF contamination guards.
3. Preserve provenance (`label_origin`, `dataset_source`, `original_fine_label`, `review_required`)
   distinguishing human-annotated hard negatives (e.g. MRPC `label=0`) from automatically mined
   candidates (which are always marked `review_required=True`).
4. Enforce connected-component grouping across document IDs, parent IDs, and normalized texts
   so hard negatives never leak across train/val/test splits.
5. Never write into `datasets/processed/`, `datasets/test/`, `datasets/raw/`, or `models/`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.dataset_pipeline import normalize_text, text_sha1
from src.exact_matching import find_exact_match
from src.sentence_dataset_pipeline import (
    EXPECTED_SOURCE_FILES,
    compute_file_sha256,
    read_verified_csv,
)
from src.similarity import build_tfidf_index, build_word_ngram_index

HARD_NEGATIVE_PIPELINE_VERSION = "1.0.0"

HARD_NEGATIVE_TYPES: tuple[str, ...] = (
    "same_topic_different_facts",
    "shared_academic_terminology",
    "generic_textbook_definition",
    "similar_vocabulary_different_meaning",
    "related_concepts_not_copied",
    "high_semantic_independent",
)

POSITIVE_TYPES: tuple[str, ...] = (
    "exact_copy",
    "light_paraphrase",
    "moderate_paraphrase",
    "heavy_paraphrase",
)

HARD_NEGATIVE_COLUMNS: list[str] = [
    "pair_id",
    "parent_pair_id",
    "parent_group_id",
    "dataset_source",
    "original_label",
    "original_fine_label",
    "label",
    "label_name",
    "is_plagiarism",
    "sample_role",  # "positive" | "easy_negative" | "hard_negative"
    "subtype",
    "label_origin",
    "review_required",
    "text_a",
    "text_b",
    "text_a_norm",
    "text_b_norm",
    "source_doc_id",
    "candidate_doc_id",
    "word_ngram_similarity",
    "tfidf_cosine_similarity",
    "sbert_similarity",
    "exact_match_indicator",
    "validation_status",
    "rejection_reason",
    "group_id",
    "split",
    "pipeline_version",
]

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
SemanticSimFn = Callable[[Sequence[str], Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class HardNegativeConfig:
    """Thresholds and guardrails for validating and mining hard-negative pairs."""

    min_chars: int = 20
    min_words: int = 4

    # Anti-contamination ceilings (mirrors src/integration.py near-duplicate cutoffs)
    max_word_ngram_for_negative: float = 0.55
    max_tfidf_for_negative: float = 0.72
    reject_exact_match_span_words: int = 8

    # Mining similarity band (challenging enough to be hard, not verbatim)
    min_tfidf_for_mined_hard_neg: float = 0.18
    min_word_ngram_for_mined_hard_neg: float = 0.08
    min_semantic_for_high_sim_neg: float = 0.55
    max_mined_per_anchor: int = 2

    # Splits
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42

    def __post_init__(self) -> None:
        if not np.isclose(self.train_ratio + self.val_ratio + self.test_ratio, 1.0, atol=1e-6):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
        if not (0.0 < self.max_word_ngram_for_negative <= 1.0):
            raise ValueError("max_word_ngram_for_negative must lie in (0, 1].")
        if not (0.0 < self.max_tfidf_for_negative <= 1.0):
            raise ValueError("max_tfidf_for_negative must lie in (0, 1].")


def ensure_safe_output_dir(output_dir: Path | str, datasets_dir: Path | str = "datasets") -> Path:
    """Refuse writes into protected dataset or production model directories."""
    out = Path(output_dir).resolve()
    ds_root = Path(datasets_dir).resolve()
    protected_paths = [
        (ds_root / "raw").resolve(),
        (ds_root / "processed").resolve(),
        (ds_root / "test").resolve(),
        Path("models").resolve(),
    ]
    for protected in protected_paths:
        if out == protected or protected in out.parents:
            raise ValueError(
                f"Refusing to write hard-negative outputs into protected directory {protected}. "
                "Use an isolated directory such as `datasets/hard_negatives`."
            )
    return out


def validate_hard_negative_pair(
    text_a: str,
    text_b: str,
    *,
    word_ngram_similarity: float,
    tfidf_cosine_similarity: float,
    sbert_similarity: float | None = None,
    config: HardNegativeConfig | None = None,
) -> dict[str, Any]:
    """Validate that a candidate negative is non-empty, independent, and uncontaminated."""
    cfg = config or HardNegativeConfig()
    na = normalize_text(text_a)
    nb = normalize_text(text_b)
    if len(na) < cfg.min_chars or len(nb) < cfg.min_chars:
        return {"valid": False, "exact_match": 0.0, "reason": "too_short_chars"}
    if len(na.split()) < cfg.min_words or len(nb.split()) < cfg.min_words:
        return {"valid": False, "exact_match": 0.0, "reason": "too_short_words"}
    if na.casefold() == nb.casefold():
        return {"valid": False, "exact_match": 1.0, "reason": "identical_normalized_text"}

    exact_info = find_exact_match(
        na, nb, min_substring_words=cfg.reject_exact_match_span_words
    )
    if exact_info["is_exact_match"]:
        return {"valid": False, "exact_match": 1.0, "reason": "long_exact_span_contamination"}

    if word_ngram_similarity >= cfg.max_word_ngram_for_negative:
        return {
            "valid": False,
            "exact_match": 0.0,
            "reason": "word_ngram_near_duplicate_contamination",
        }
    if tfidf_cosine_similarity >= cfg.max_tfidf_for_negative:
        return {
            "valid": False,
            "exact_match": 0.0,
            "reason": "tfidf_near_duplicate_contamination",
        }

    is_hard = (
        tfidf_cosine_similarity >= cfg.min_tfidf_for_mined_hard_neg
        or word_ngram_similarity >= cfg.min_word_ngram_for_mined_hard_neg
        or (sbert_similarity is not None and sbert_similarity >= cfg.min_semantic_for_high_sim_neg)
    )
    return {
        "valid": True,
        "exact_match": 0.0,
        "reason": None,
        "meets_hard_band": bool(is_hard),
    }


def extract_mrpc_hard_negatives(
    mrpc_df: pd.DataFrame,
    *,
    config: HardNegativeConfig | None = None,
    semantic_sim_fn: SemanticSimFn | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract human-annotated MRPC non-paraphrases as validated hard negatives.

    Returns `(accepted_df, rejected_df)`.
    """
    cfg = config or HardNegativeConfig()
    neg_rows = mrpc_df[
        (mrpc_df["dataset_source"].astype(str).str.lower() == "mrpc")
        & (mrpc_df["label"].astype(int) == 0)
    ].copy()
    if neg_rows.empty:
        return pd.DataFrame(columns=HARD_NEGATIVE_COLUMNS), pd.DataFrame()

    texts_a = [str(x) for x in neg_rows["text_a"]]
    texts_b = [str(x) for x in neg_rows["text_b"]]
    corpus_map = {f"a_{i}": t for i, t in enumerate(texts_a)}
    corpus_map.update({f"b_{i}": t for i, t in enumerate(texts_b)})
    tfidf_idx = build_tfidf_index(corpus_map)
    wng_idx = build_word_ngram_index(corpus_map, n=2)

    sem_scores: np.ndarray | None = None
    if semantic_sim_fn is not None:
        sem_scores = np.asarray(semantic_sim_fn(texts_a, texts_b), dtype=np.float32)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for pos, row in enumerate(neg_rows.itertuples(index=False)):
        ta, tb = str(row.text_a), str(row.text_b)
        na, nb = normalize_text(ta), normalize_text(tb)
        wng_sim = float(wng_idx.score_docs(ta, [f"b_{pos}"])[f"b_{pos}"])
        tf_sim = float(tfidf_idx.score_docs(ta, [f"b_{pos}"])[f"b_{pos}"])
        sem_sim = float(sem_scores[pos]) if sem_scores is not None else None
        val = validate_hard_negative_pair(
            ta,
            tb,
            word_ngram_similarity=wng_sim,
            tfidf_cosine_similarity=tf_sim,
            sbert_similarity=sem_sim,
            config=cfg,
        )
        subtype = (
            "high_semantic_independent"
            if (sem_sim is not None and sem_sim >= cfg.min_semantic_for_high_sim_neg)
            else "same_topic_different_facts"
        )
        record = {
            "pair_id": f"hn_mrpc_{row.pair_id}",
            "parent_pair_id": str(row.pair_id),
            "parent_group_id": str(getattr(row, "group_id", "")),
            "dataset_source": "mrpc",
            "original_label": 0,
            "original_fine_label": str(getattr(row, "fine_label", "mrpc_non_paraphrase")),
            "label": 0,
            "label_name": "non_plagiarism",
            "is_plagiarism": 0,
            "sample_role": "hard_negative",
            "subtype": subtype,
            "label_origin": "direct_human_annotation_mrpc",
            "review_required": False,
            "text_a": ta,
            "text_b": tb,
            "text_a_norm": na,
            "text_b_norm": nb,
            "source_doc_id": str(getattr(row, "source_doc_id", "")),
            "candidate_doc_id": str(getattr(row, "candidate_doc_id", "")),
            "word_ngram_similarity": round(wng_sim, 6),
            "tfidf_cosine_similarity": round(tf_sim, 6),
            "sbert_similarity": round(sem_sim, 6) if sem_sim is not None else np.nan,
            "exact_match_indicator": float(val["exact_match"]),
            "validation_status": "accepted" if val["valid"] else "rejected",
            "rejection_reason": val["reason"],
            "group_id": "",
            "split": "",
            "pipeline_version": HARD_NEGATIVE_PIPELINE_VERSION,
        }
        if val["valid"]:
            accepted.append(record)
        else:
            rejected.append(record)

    return pd.DataFrame(accepted, columns=HARD_NEGATIVE_COLUMNS), pd.DataFrame(rejected)


def mine_hard_negatives_from_verified_pool(
    verified_non_plag_sentences: Sequence[Mapping[str, Any]],
    *,
    config: HardNegativeConfig | None = None,
    semantic_sim_fn: SemanticSimFn | None = None,
    excluded_doc_pairs: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mine high-overlap hard negatives strictly from verified non-plagiarized sentences.

    Each input mapping must contain: `doc_id`, `text`, and optionally `pool_id` (to keep
    mining strictly inside a single split pool and prevent cross-split bridges).
    All mined candidates are marked `review_required=True` and
    `label_origin="mined_from_verified_non_plagiarized_pool"` for transparent provenance.
    """
    cfg = config or HardNegativeConfig()
    forbidden = excluded_doc_pairs or set()
    if len(verified_non_plag_sentences) < 2:
        return pd.DataFrame(columns=HARD_NEGATIVE_COLUMNS), pd.DataFrame()

    # Partition by pool_id so mining never pairs documents from different split pools
    by_pool: dict[str, list[dict[str, str]]] = defaultdict(list)
    for idx, item in enumerate(verified_non_plag_sentences):
        doc_id = str(item.get("doc_id", "")).strip()
        text = str(item.get("text", "")).strip()
        pool_id = str(item.get("pool_id", "default"))
        if not doc_id or len(normalize_text(text)) < cfg.min_chars:
            continue
        by_pool[pool_id].append(
            {
                "item_id": f"{pool_id}::{idx}",
                "doc_id": doc_id,
                "text": text,
                "norm": normalize_text(text),
            }
        )

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_sym: set[str] = set()

    for pool_id, items in sorted(by_pool.items()):
        if len(items) < 2:
            continue
        corpus = {it["item_id"]: it["text"] for it in items}
        by_id = {it["item_id"]: it for it in items}
        tfidf_idx = build_tfidf_index(corpus)
        wng_idx = build_word_ngram_index(corpus, n=2)

        for anchor in items:
            a_id = anchor["item_id"]
            a_doc = anchor["doc_id"]
            tf_hits = tfidf_idx.query(
                anchor["text"],
                top_k=15,
                min_similarity=cfg.min_tfidf_for_mined_hard_neg,
            )
            picked = 0
            for hit in tf_hits:
                if picked >= cfg.max_mined_per_anchor:
                    break
                b_id = str(hit["doc_id"])
                if b_id == a_id:
                    continue
                cand = by_id[b_id]
                b_doc = cand["doc_id"]
                if a_doc == b_doc:
                    continue  # Require different documents
                if (a_doc, b_doc) in forbidden or (b_doc, a_doc) in forbidden:
                    continue

                ha, hb = text_sha1(anchor["norm"]), text_sha1(cand["norm"])
                sym = f"{min(ha, hb)}_{max(ha, hb)}"
                if sym in seen_sym:
                    continue

                tf_sim = float(hit["tfidf_cosine_similarity"])
                wng_sim = float(wng_idx.score_docs(anchor["text"], [b_id])[b_id])
                sem_sim: float | None = None
                if semantic_sim_fn is not None:
                    sem_sim = float(semantic_sim_fn([anchor["text"]], [cand["text"]])[0])

                val = validate_hard_negative_pair(
                    anchor["text"],
                    cand["text"],
                    word_ngram_similarity=wng_sim,
                    tfidf_cosine_similarity=tf_sim,
                    sbert_similarity=sem_sim,
                    config=cfg,
                )
                seen_sym.add(sym)

                if sem_sim is not None and sem_sim >= cfg.min_semantic_for_high_sim_neg:
                    subtype = "high_semantic_independent"
                elif wng_sim >= cfg.min_word_ngram_for_mined_hard_neg:
                    subtype = "shared_academic_terminology"
                else:
                    subtype = "related_concepts_not_copied"

                record = {
                    "pair_id": f"hn_mined_{pool_id}_{len(accepted) + len(rejected):05d}",
                    "parent_pair_id": f"{a_doc}__{b_doc}",
                    "parent_group_id": f"pool_{pool_id}",
                    "dataset_source": "mined_verified_non_plag",
                    "original_label": 0,
                    "original_fine_label": "verified_non_plag_pool",
                    "label": 0,
                    "label_name": "non_plagiarism",
                    "is_plagiarism": 0,
                    "sample_role": "hard_negative",
                    "subtype": subtype,
                    "label_origin": "mined_from_verified_non_plagiarized_pool",
                    "review_required": True,
                    "text_a": anchor["text"],
                    "text_b": cand["text"],
                    "text_a_norm": anchor["norm"],
                    "text_b_norm": cand["norm"],
                    "source_doc_id": a_doc,
                    "candidate_doc_id": b_doc,
                    "word_ngram_similarity": round(wng_sim, 6),
                    "tfidf_cosine_similarity": round(tf_sim, 6),
                    "sbert_similarity": round(sem_sim, 6) if sem_sim is not None else np.nan,
                    "exact_match_indicator": float(val["exact_match"]),
                    "validation_status": "accepted" if val["valid"] else "rejected",
                    "rejection_reason": val["reason"],
                    "group_id": "",
                    "split": "",
                    "pipeline_version": HARD_NEGATIVE_PIPELINE_VERSION,
                }
                if val["valid"] and val.get("meets_hard_band"):
                    accepted.append(record)
                    picked += 1
                else:
                    if val["valid"] and not val.get("meets_hard_band"):
                        record["validation_status"] = "rejected"
                        record["rejection_reason"] = "below_hard_negative_threshold"
                    rejected.append(record)

    return pd.DataFrame(accepted, columns=HARD_NEGATIVE_COLUMNS), pd.DataFrame(rejected)


def assign_and_split_hard_negative_dataset(
    df: pd.DataFrame,
    *,
    config: HardNegativeConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate, connect-component group, stratify by (label, sample_role, subtype), and verify 0 leakage."""
    cfg = config or HardNegativeConfig()
    if df.empty:
        return df.copy(), {"total_leakage_violations": 0}

    out = df.copy().reset_index(drop=True)
    ha = out["text_a_norm"].map(text_sha1)
    hb = out["text_b_norm"].map(text_sha1)
    out["_sym"] = [f"{min(a, b)}_{max(a, b)}" for a, b in zip(ha, hb)]

    # Remove label conflicts and symmetric duplicates
    conflict = out.groupby("_sym")["label"].transform("nunique") > 1
    out = out.loc[~conflict].copy()
    out = out.drop_duplicates(subset=["_sym"], keep="first").drop(columns=["_sym"]).reset_index(drop=True)

    # Connected-component grouping
    n = len(out)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen: dict[str, int] = {}

    def link(key: str, idx: int) -> None:
        if key in seen:
            union(seen[key], idx)
        else:
            seen[key] = idx

    for idx, row in enumerate(out.itertuples(index=False)):
        for val, prefix in (
            (getattr(row, "source_doc_id", ""), "doc"),
            (getattr(row, "candidate_doc_id", ""), "doc"),
            (getattr(row, "parent_pair_id", ""), "ppair"),
            (getattr(row, "parent_group_id", ""), "pgrp"),
        ):
            s = str(val).strip()
            if s and s != "nan":
                link(f"{prefix}:{s}", idx)
        link(f"txt:{text_sha1(str(row.text_a_norm))}", idx)
        link(f"txt:{text_sha1(str(row.text_b_norm))}", idx)

    root_to_gid: dict[int, str] = {}
    gids: list[str] = []
    for idx in range(n):
        r = find(idx)
        if r not in root_to_gid:
            root_to_gid[r] = f"hn_g{len(root_to_gid):05d}"
        gids.append(root_to_gid[r])
    out["group_id"] = gids

    # Stratified allocation by subtype (keeps hard/easy negatives and all 4 positive tiers balanced)
    rng = np.random.default_rng(cfg.random_state)
    ratios = {"train": cfg.train_ratio, "val": cfg.val_ratio, "test": cfg.test_ratio}
    targets = {sp: len(out) * r for sp, r in ratios.items()}
    subtypes = sorted(out["subtype"].astype(str).unique().tolist())
    sub_totals = out["subtype"].astype(str).value_counts().to_dict()
    sub_targets = {
        sp: {st: sub_totals[st] * ratios[sp] for st in subtypes}
        for sp in ("train", "val", "test")
    }

    grp_recs = []
    for gid, grp in out.groupby("group_id"):
        grp_recs.append(
            {
                "group_id": str(gid),
                "size": int(len(grp)),
                "sub_counts": Counter(grp["subtype"].astype(str)),
                "tie": float(rng.random()),
            }
        )
    grp_recs.sort(key=lambda r: (-r["size"], r["tie"]))

    counts = {"train": 0, "val": 0, "test": 0}
    sub_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    gid_to_split: dict[str, str] = {}

    for rec in grp_recs:
        g_size = rec["size"]
        best_sp = "train"
        best_score = -1e18
        for sp in ("train", "val", "test"):
            size_def = (targets[sp] - counts[sp]) / max(targets[sp], 1.0)
            st_gain = sum(
                ((sub_targets[sp][st] - sub_counts[sp][st]) / max(sub_targets[sp][st], 1.0))
                * (cnt / max(g_size, 1))
                for st, cnt in rec["sub_counts"].items()
            )
            overflow = max(0.0, (counts[sp] + g_size - targets[sp] * 1.20) / max(targets[sp], 1.0))
            score = 0.45 * size_def + 0.55 * st_gain - 2.0 * overflow
            if score > best_score:
                best_score = score
                best_sp = sp
        gid_to_split[rec["group_id"]] = best_sp
        counts[best_sp] += g_size
        sub_counts[best_sp].update(rec["sub_counts"])

    out["split"] = out["group_id"].map(gid_to_split)

    # Verify zero cross-split leakage
    splits = ("train", "val", "test")
    def _ov(sets: dict[str, set[str]]) -> int:
        return (
            len(sets["train"] & sets["val"])
            + len(sets["train"] & sets["test"])
            + len(sets["val"] & sets["test"])
        )

    leakage: dict[str, int] = {}
    for col in ("group_id", "parent_pair_id", "parent_group_id", "text_a_norm", "text_b_norm"):
        sets = {
            sp: {str(v) for v in out.loc[out["split"] == sp, col].dropna() if str(v).strip() and str(v) != "nan"}
            for sp in splits
        }
        leakage[f"{col}_cross_split_overlap"] = _ov(sets)

    doc_sets = {
        sp: {
            str(v)
            for v in pd.concat(
                [out.loc[out["split"] == sp, "source_doc_id"], out.loc[out["split"] == sp, "candidate_doc_id"]]
            ).dropna()
            if str(v).strip() and str(v) != "nan"
        }
        for sp in splits
    }
    leakage["doc_id_cross_split_overlap"] = _ov(doc_sets)

    sym_sets = {
        sp: {
            f"{min(a, b)}_{max(a, b)}"
            for a, b in zip(
                out.loc[out["split"] == sp, "text_a_norm"].map(text_sha1),
                out.loc[out["split"] == sp, "text_b_norm"].map(text_sha1),
            )
        }
        for sp in splits
    }
    leakage["symmetric_pair_cross_split_overlap"] = _ov(sym_sets)
    leakage["total_leakage_violations"] = int(sum(leakage.values()))
    return out[HARD_NEGATIVE_COLUMNS], leakage


def build_hard_negatives_from_real_datasets(
    *,
    datasets_dir: Path | str = "datasets",
    output_dir: Path | str = "datasets/hard_negatives",
    include_mrpc_negatives: bool = True,
    mine_from_pan: bool = True,
    config: HardNegativeConfig | None = None,
    semantic_sim_fn: SemanticSimFn | None = None,
) -> dict[str, Any]:
    """Curate validated hard negatives from materialized real datasets (refuses LFS pointers)."""
    cfg = config or HardNegativeConfig()
    out_dir = ensure_safe_output_dir(output_dir, datasets_dir=datasets_dir)
    ds_root = Path(datasets_dir)
    provenance: dict[str, Any] = {}
    accepted_parts: list[pd.DataFrame] = []
    rejected_parts: list[pd.DataFrame] = []

    if include_mrpc_negatives:
        mrpc_frames = []
        for key in ("mrpc_train", "mrpc_val", "mrpc_test"):
            p = ds_root / EXPECTED_SOURCE_FILES[key]
            df = read_verified_csv(p)
            provenance[key] = {"sha256": compute_file_sha256(p), "rows": int(len(df))}
            mrpc_frames.append(df)
        acc, rej = extract_mrpc_hard_negatives(
            pd.concat(mrpc_frames, ignore_index=True),
            config=cfg,
            semantic_sim_fn=semantic_sim_fn,
        )
        accepted_parts.append(acc)
        rejected_parts.append(rej)

    if mine_from_pan:
        pan_frames = []
        for key in ("plagiarism_train", "plagiarism_val", "plagiarism_test"):
            p = ds_root / EXPECTED_SOURCE_FILES[key]
            df = read_verified_csv(p)
            provenance[key] = {"sha256": compute_file_sha256(p), "rows": int(len(df))}
            pan_frames.append(df)
        pan_all = pd.concat(pan_frames, ignore_index=True)
        forbidden = set(
            zip(
                pan_all.loc[pan_all["label"] == 1, "source_doc_id"].astype(str),
                pan_all.loc[pan_all["label"] == 1, "candidate_doc_id"].astype(str),
            )
        )
        neg_only = pan_all[pan_all["label"] == 0]
        pool_items: list[dict[str, str]] = []
        for row in neg_only.itertuples(index=False):
            sp = str(getattr(row, "split", "train"))
            pool_items.append({"doc_id": str(row.source_doc_id), "text": str(row.text_a), "pool_id": sp})
            pool_items.append({"doc_id": str(row.candidate_doc_id), "text": str(row.text_b), "pool_id": sp})
        acc, rej = mine_hard_negatives_from_verified_pool(
            pool_items,
            config=cfg,
            semantic_sim_fn=semantic_sim_fn,
            excluded_doc_pairs=forbidden,
        )
        accepted_parts.append(acc)
        rejected_parts.append(rej)

    accepted_all = pd.concat(accepted_parts, ignore_index=True) if accepted_parts else pd.DataFrame(columns=HARD_NEGATIVE_COLUMNS)
    rejected_all = pd.concat(rejected_parts, ignore_index=True) if rejected_parts else pd.DataFrame()
    final_df, leakage = assign_and_split_hard_negative_dataset(accepted_all, config=cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        final_df[final_df["split"] == sp].to_csv(out_dir / f"hard_negatives_{sp}.csv", index=False)
    rejected_all.to_csv(out_dir / "hard_negatives_rejected_audit.csv", index=False)

    summary = {
        "pipeline_version": HARD_NEGATIVE_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "source_provenance": provenance,
        "accepted_count": int(len(final_df)),
        "rejected_count": int(len(rejected_all)),
        "rejection_reasons": (
            rejected_all["rejection_reason"].value_counts(dropna=False).to_dict()
            if not rejected_all.empty and "rejection_reason" in rejected_all.columns
            else {}
        ),
        "subtype_counts": final_df["subtype"].value_counts().to_dict() if not final_df.empty else {},
        "leakage_checks": leakage,
    }
    (out_dir / "hard_negatives_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"data": final_df, "rejected": rejected_all, "summary": summary}
