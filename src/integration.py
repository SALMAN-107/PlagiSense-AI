"""Orchestrate document processing, hybrid candidate retrieval, and similarity analysis."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.classifier import load_model_bundle, predict_similarity_type
from src.evaluation import summarize_analysis
from src.exact_matching import find_exact_match
from src.minhash_lsh import (
    LSHIndexBundle,
    build_lsh_index,
    exact_jaccard,
    generate_shingles,
    retrieve_candidates,
)
from src.preprocessing import clean_text, split_sentences
from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    FEATURE_COLUMNS,
    extract_pair_features,
    generate_embeddings,
)
from src.similarity import (
    TfidfRetrievalIndex,
    WordNgramIndex,
    build_tfidf_index,
    build_word_ngram_index,
    compute_tfidf_cosine_batch,
    compute_word_ngram_similarity,
)

_MAX_EXHAUSTIVE_PASSAGES = 200
_MAX_CANDIDATES_PER_SENTENCE = 40
_NEAR_WORD_NGRAM_THRESHOLD = 0.55
_NEAR_TFIDF_THRESHOLD = 0.72
_PARAPHRASE_SEMANTIC_THRESHOLD = 0.65
_MAX_CACHED_INDICES = 8

_INDEX_CACHE_LOCK = threading.Lock()
_RETRIEVAL_INDEX_CACHE: OrderedDict[tuple[Any, ...], "HybridRetrievalIndex"] = OrderedDict()

ProgressCallback = Callable[[float, str], None]
EmbeddingFn = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class HybridRetrievalConfig:
    """Configurable thresholds, limits, and ranking weights for hybrid retrieval.

    Justification of default ranking weights (sum = 1.0 when semantic runs):
    - `weight_semantic = 0.40`: Primary signal for heavy paraphrases with low lexical overlap,
      while also scoring verbatim and light rewrites highly.
    - `weight_tfidf = 0.28`: IDF-weighted unigram/bigram overlap resists synonym churn better
      than strict bigram Jaccard and suppresses boilerplate terms.
    - `weight_word_ngram = 0.20`: Rewards contiguous phrase preservation (distinguishes
      verbatim/light rewrites from loose topical overlap).
    - `weight_minhash = 0.12`: Corroborates approximate shingle overlap from LSH without
      double-counting n-gram evidence too heavily.
    When the semantic stage is skipped (adaptive fast path or `semantic_mode="off"`),
    the active lexical weights are renormalized to keep `hybrid_score` in [0, 1].
    """

    max_candidates_per_sentence: int = _MAX_CANDIDATES_PER_SENTENCE
    per_stage_top_k: int = _MAX_CANDIDATES_PER_SENTENCE
    max_exhaustive_passages: int = 0

    # MinHash / LSH
    lsh_threshold: float = 0.20
    num_perm: int = 128
    shingle_k: int = 2
    lowercase: bool = True
    strip_punctuation: bool = True
    min_lsh_estimated_jaccard: float = 0.08

    # Word n-gram inverted index
    word_ngram_n: int = 2
    word_ngram_min_score: float = 0.08
    max_posting_fraction: float = 0.70

    # TF-IDF sparse cosine index
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    tfidf_max_features: int = 25000
    tfidf_max_df: float = 0.85
    tfidf_min_score: float = 0.12

    # Multi-stage trigger thresholds (lexical expansion runs whenever LSH is weak,
    # NOT only when LSH returns zero candidates)
    strong_lsh_jaccard_threshold: float = 0.65
    min_strong_candidates: int = 1
    short_text_word_threshold: int = 4

    # Semantic embedding stage
    enable_semantic: bool = True
    semantic_mode: str = "adaptive"  # "adaptive" | "always" | "off"
    semantic_model_name: str = DEFAULT_SBERT_MODEL
    semantic_min_score: float = 0.48
    semantic_trigger_lexical_threshold: float = _NEAR_WORD_NGRAM_THRESHOLD
    semantic_trigger_tfidf_threshold: float = _NEAR_TFIDF_THRESHOLD
    semantic_device: str | None = None

    # Ranking weights and final cutoff
    weight_semantic: float = 0.40
    weight_tfidf: float = 0.28
    weight_word_ngram: float = 0.20
    weight_minhash: float = 0.12
    min_hybrid_score: float = 0.10

    use_cache: bool = True

    def __post_init__(self) -> None:
        if self.max_candidates_per_sentence < 1:
            raise ValueError("max_candidates_per_sentence must be >= 1.")
        if self.per_stage_top_k < 1:
            raise ValueError("per_stage_top_k must be >= 1.")
        if not (0.0 < self.lsh_threshold < 1.0):
            raise ValueError(f"lsh_threshold must lie in (0, 1), got {self.lsh_threshold}")
        if self.semantic_mode not in {"adaptive", "always", "off"}:
            raise ValueError(
                f"semantic_mode must be 'adaptive', 'always', or 'off', got {self.semantic_mode!r}"
            )
        if self.shingle_k < 1 or self.word_ngram_n < 1:
            raise ValueError("shingle_k and word_ngram_n must be >= 1.")
        if (
            self.weight_semantic < 0
            or self.weight_tfidf < 0
            or self.weight_word_ngram < 0
            or self.weight_minhash < 0
        ):
            raise ValueError("Ranking weights must be non-negative.")

    def index_cache_key(self) -> tuple[Any, ...]:
        """Subset of config fields that alter the built reference indices."""
        return (
            self.lsh_threshold,
            self.num_perm,
            self.shingle_k,
            self.lowercase,
            self.strip_punctuation,
            self.word_ngram_n,
            self.max_posting_fraction,
            self.tfidf_ngram_range,
            self.tfidf_max_features,
            self.tfidf_max_df,
        )


@dataclass
class HybridRetrievalIndex:
    """Reusable cached reference representations for hybrid candidate retrieval."""

    content_hash: str
    passage_ids: tuple[str, ...]
    passages: dict[str, str]
    lsh_index: LSHIndexBundle
    word_ngram_index: WordNgramIndex
    tfidf_index: TfidfRetrievalIndex
    build_time_sec: float = 0.0
    embedding_cache: dict[tuple[str, str | None, int | None], np.ndarray] = field(
        default_factory=dict
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __len__(self) -> int:
        return len(self.passage_ids)

    def get_passage_embeddings(
        self,
        *,
        model_name: str = DEFAULT_SBERT_MODEL,
        device: str | None = None,
        embedding_fn: EmbeddingFn | None = None,
    ) -> np.ndarray:
        """Lazily encode and cache normalized passage embeddings for semantic retrieval."""
        fn_tag = id(embedding_fn) if embedding_fn is not None else None
        key = (model_name, device, fn_tag)
        with self._lock:
            cached = self.embedding_cache.get(key)
            if cached is not None:
                return cached
        texts = [self.passages[pid] for pid in self.passage_ids]
        if not texts:
            empty = np.empty((0, 0), dtype=np.float32)
            with self._lock:
                self.embedding_cache[key] = empty
            return empty
        if embedding_fn is not None:
            raw = np.asarray(embedding_fn(texts), dtype=np.float32)
        else:
            raw = np.asarray(
                generate_embeddings(
                    texts,
                    model_name=model_name,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    device=device,
                ),
                dtype=np.float32,
            )
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        normalized = (raw / norms).astype(np.float32, copy=False)
        with self._lock:
            self.embedding_cache[key] = normalized
        return normalized


def clear_retrieval_cache() -> None:
    """Clear all cached hybrid retrieval indices and their passage embeddings."""
    with _INDEX_CACHE_LOCK:
        _RETRIEVAL_INDEX_CACHE.clear()


def _compute_corpus_hash(passages: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for pid in sorted(passages):
        hasher.update(str(pid).encode("utf-8", errors="replace"))
        hasher.update(b"\x1f")
        hasher.update(str(passages[pid]).encode("utf-8", errors="replace"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()


def build_hybrid_retrieval_index(
    passages: Mapping[str, str],
    config: HybridRetrievalConfig | None = None,
) -> tuple[HybridRetrievalIndex, bool]:
    """Build or reuse a cached HybridRetrievalIndex for reference passages.

    Returns `(index, cache_hit)`.
    """
    cfg = config or HybridRetrievalConfig()
    normalized_passages = {str(pid): str(text) for pid, text in passages.items()}
    content_hash = _compute_corpus_hash(normalized_passages)
    cache_key = (content_hash, cfg.index_cache_key())

    if cfg.use_cache:
        with _INDEX_CACHE_LOCK:
            cached = _RETRIEVAL_INDEX_CACHE.get(cache_key)
            if cached is not None:
                _RETRIEVAL_INDEX_CACHE.move_to_end(cache_key)
                return cached, True

    t0 = time.perf_counter()
    passage_ids = tuple(normalized_passages.keys())
    lsh_index = build_lsh_index(
        normalized_passages,
        threshold=cfg.lsh_threshold,
        num_perm=cfg.num_perm,
        k=cfg.shingle_k,
        lowercase=cfg.lowercase,
        strip_punctuation=cfg.strip_punctuation,
        store_shingles=True,
        skip_empty_shingles=True,
    )
    word_ngram_index = build_word_ngram_index(
        normalized_passages,
        n=cfg.word_ngram_n,
        lowercase=cfg.lowercase,
        strip_punctuation=cfg.strip_punctuation,
        max_posting_fraction=cfg.max_posting_fraction,
    )
    tfidf_index = build_tfidf_index(
        normalized_passages,
        ngram_range=cfg.tfidf_ngram_range,
        max_features=cfg.tfidf_max_features,
        max_df=cfg.tfidf_max_df,
    )
    index = HybridRetrievalIndex(
        content_hash=content_hash,
        passage_ids=passage_ids,
        passages=normalized_passages,
        lsh_index=lsh_index,
        word_ngram_index=word_ngram_index,
        tfidf_index=tfidf_index,
        build_time_sec=time.perf_counter() - t0,
    )

    if cfg.use_cache:
        with _INDEX_CACHE_LOCK:
            _RETRIEVAL_INDEX_CACHE[cache_key] = index
            _RETRIEVAL_INDEX_CACHE.move_to_end(cache_key)
            while len(_RETRIEVAL_INDEX_CACHE) > _MAX_CACHED_INDICES:
                _RETRIEVAL_INDEX_CACHE.popitem(last=False)

    return index, False


def _compute_hybrid_score(
    *,
    estimated_jaccard: float | None,
    exact_jacc: float | None,
    word_ngram_sim: float,
    tfidf_sim: float,
    semantic_sim: float | None,
    config: HybridRetrievalConfig,
) -> float:
    """Compute a bounded [0, 1] justified ranking score across active signals."""
    mh_signal = float(
        exact_jacc
        if exact_jacc is not None
        else (estimated_jaccard if estimated_jaccard is not None else 0.0)
    )
    if semantic_sim is not None:
        sem_pos = max(0.0, float(semantic_sim))
        weight_sum = (
            config.weight_semantic
            + config.weight_tfidf
            + config.weight_word_ngram
            + config.weight_minhash
        )
        if weight_sum <= 0.0:
            return 0.0
        score = (
            config.weight_semantic * sem_pos
            + config.weight_tfidf * max(0.0, tfidf_sim)
            + config.weight_word_ngram * max(0.0, word_ngram_sim)
            + config.weight_minhash * max(0.0, mh_signal)
        ) / weight_sum
    else:
        weight_sum = (
            config.weight_tfidf + config.weight_word_ngram + config.weight_minhash
        )
        if weight_sum <= 0.0:
            return 0.0
        score = (
            config.weight_tfidf * max(0.0, tfidf_sim)
            + config.weight_word_ngram * max(0.0, word_ngram_sim)
            + config.weight_minhash * max(0.0, mh_signal)
        ) / weight_sum
    return float(np.clip(score, 0.0, 1.0))


def _encode_query_embedding(
    query_text: str,
    *,
    model_name: str,
    device: str | None,
    embedding_fn: EmbeddingFn | None,
) -> np.ndarray | None:
    if embedding_fn is not None:
        raw = np.asarray(embedding_fn([query_text]), dtype=np.float32)
        vec = raw[0] if raw.ndim == 2 else raw
    else:
        vec = np.asarray(
            generate_embeddings(
                query_text,
                model_name=model_name,
                normalize_embeddings=True,
                show_progress_bar=False,
                device=device,
            ),
            dtype=np.float32,
        )
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return None
    return (vec / norm).astype(np.float32, copy=False)


def retrieve_hybrid_candidates(
    query_text: str,
    index: HybridRetrievalIndex,
    *,
    config: HybridRetrievalConfig | None = None,
    embedding_fn: EmbeddingFn | None = None,
    query_embedding: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve deduplicated, ranked candidates combining LSH, word n-gram, TF-IDF, and SBERT.

    Returns `(candidates, query_stats)`.
    """
    cfg = config or HybridRetrievalConfig()
    cleaned = clean_text(query_text) if query_text is not None else ""
    stats: dict[str, Any] = {
        "lsh_hits": 0,
        "tfidf_hits": 0,
        "word_ngram_hits": 0,
        "semantic_hits": 0,
        "lexical_fallback_triggered": False,
        "semantic_fallback_triggered": False,
        "is_short_query": False,
        "is_empty_query": False,
    }
    if not cleaned or len(index) == 0:
        stats["is_empty_query"] = not cleaned
        return [], stats

    q_words, q_ngrams, q_unigrams = index.word_ngram_index._query_representations(cleaned)
    if not q_words:
        stats["is_empty_query"] = True
        return [], stats

    is_short = len(q_words) < cfg.short_text_word_threshold
    stats["is_short_query"] = is_short

    # Precompute MinHash query shingles once (reused if shingle_k == word_ngram_n)
    if cfg.shingle_k == cfg.word_ngram_n:
        q_shingles = q_ngrams
    else:
        q_shingles = generate_shingles(
            cleaned,
            k=cfg.shingle_k,
            lowercase=cfg.lowercase,
            strip_punctuation=cfg.strip_punctuation,
        )

    # Candidate pool keyed by passage_id (guarantees zero duplicates)
    pool: dict[str, dict[str, Any]] = {}

    def _entry(pid: str) -> dict[str, Any]:
        item = pool.get(pid)
        if item is None:
            item = {
                "doc_id": pid,
                "passage_id": pid,
                "estimated_jaccard": None,
                "exact_jaccard": None,
                "word_ngram_similarity": 0.0,
                "tfidf_cosine_similarity": 0.0,
                "semantic_similarity": None,
                "sources": set(),
            }
            pool[pid] = item
        return item

    # Stage 1: Fast MinHash / LSH bucket retrieval
    lsh_hits: list[dict[str, Any]] = []
    if q_shingles:
        lsh_hits = retrieve_candidates(
            cleaned,
            index.lsh_index,
            top_k=cfg.per_stage_top_k,
            min_similarity=cfg.min_lsh_estimated_jaccard,
            include_exact_jaccard=True,
            query_shingles=q_shingles,
        )
    stats["lsh_hits"] = len(lsh_hits)
    strong_lsh_count = 0
    for hit in lsh_hits:
        pid = str(hit["doc_id"])
        est = hit.get("estimated_jaccard")
        ex = hit.get("exact_jaccard")
        entry = _entry(pid)
        entry["estimated_jaccard"] = float(est) if est is not None else None
        entry["exact_jaccard"] = float(ex) if ex is not None else None
        entry["sources"].add("lsh")
        strength = float(ex if ex is not None else (est or 0.0))
        if strength >= cfg.strong_lsh_jaccard_threshold:
            strong_lsh_count += 1

    # Stage 2: Lexical expansion (TF-IDF sparse cosine + word n-gram inverted index)
    # Triggered whenever LSH lacks strong high-confidence hits OR query is short
    # (NOT only when LSH returns zero candidates!).
    need_lexical = (
        strong_lsh_count < cfg.min_strong_candidates
        or is_short
        or len(index) <= cfg.max_exhaustive_passages
    )
    if need_lexical:
        stats["lexical_fallback_triggered"] = True

        # 2a. Sparse TF-IDF cosine retrieval (scores only non-zero postings)
        tfidf_hits = index.tfidf_index.query(
            cleaned,
            top_k=cfg.per_stage_top_k,
            min_similarity=cfg.tfidf_min_score,
        )
        stats["tfidf_hits"] = len(tfidf_hits)
        for hit in tfidf_hits:
            pid = str(hit["doc_id"])
            entry = _entry(pid)
            entry["tfidf_cosine_similarity"] = max(
                entry["tfidf_cosine_similarity"],
                float(hit["tfidf_cosine_similarity"]),
            )
            entry["sources"].add("tfidf")

        # 2b. Word n-gram inverted-index retrieval (with unigram fallback for short text)
        wng_hits = index.word_ngram_index.query(
            cleaned,
            top_k=cfg.per_stage_top_k,
            min_similarity=cfg.word_ngram_min_score,
            use_unigram_fallback=is_short or not q_ngrams,
        )
        stats["word_ngram_hits"] = len(wng_hits)
        for hit in wng_hits:
            pid = str(hit["doc_id"])
            entry = _entry(pid)
            entry["word_ngram_similarity"] = max(
                entry["word_ngram_similarity"],
                float(hit["word_ngram_similarity"]),
            )
            entry["sources"].add("word_ngram")

    # Small optional exhaustive seed only when explicitly configured
    if cfg.max_exhaustive_passages > 0 and len(index) <= cfg.max_exhaustive_passages:
        for pid in index.passage_ids:
            _entry(pid)

    # Cross-score missing lexical metrics ONLY for the small merged candidate pool
    if pool:
        pool_ids = list(pool.keys())
        missing_tfidf = [pid for pid in pool_ids if "tfidf" not in pool[pid]["sources"]]
        if missing_tfidf:
            tfidf_scores = index.tfidf_index.score_docs(cleaned, missing_tfidf)
            for pid, score in tfidf_scores.items():
                pool[pid]["tfidf_cosine_similarity"] = score
        missing_wng = [pid for pid in pool_ids if "word_ngram" not in pool[pid]["sources"]]
        if missing_wng:
            wng_scores = index.word_ngram_index.score_docs(
                cleaned,
                missing_wng,
                query_ngrams=q_ngrams,
                query_unigrams=q_unigrams,
            )
            for pid, score in wng_scores.items():
                pool[pid]["word_ngram_similarity"] = score
        if q_shingles:
            for pid in pool_ids:
                if pool[pid]["exact_jaccard"] is None and pid in index.lsh_index.shingles:
                    pool[pid]["exact_jaccard"] = round(
                        exact_jaccard(q_shingles, index.lsh_index.shingles[pid]), 6
                    )

    # Decide whether Stage 3 (semantic embedding similarity) should run
    best_word_ngram = max(
        (item["word_ngram_similarity"] for item in pool.values()), default=0.0
    )
    best_tfidf = max(
        (item["tfidf_cosine_similarity"] for item in pool.values()), default=0.0
    )
    best_exact_jacc = max(
        (item["exact_jaccard"] or 0.0 for item in pool.values()), default=0.0
    )
    has_strong_lexical = (
        best_exact_jacc >= cfg.strong_lsh_jaccard_threshold
        or best_word_ngram >= cfg.semantic_trigger_lexical_threshold
        or best_tfidf >= cfg.semantic_trigger_tfidf_threshold
    )

    run_semantic = False
    if cfg.enable_semantic and cfg.semantic_mode != "off":
        if cfg.semantic_mode == "always":
            run_semantic = True
        elif cfg.semantic_mode == "adaptive":
            run_semantic = (not has_strong_lexical) or len(pool) == 0

    semantic_ran = False
    if run_semantic:
        q_emb = (
            np.asarray(query_embedding, dtype=np.float32)
            if query_embedding is not None
            else _encode_query_embedding(
                cleaned,
                model_name=cfg.semantic_model_name,
                device=cfg.semantic_device,
                embedding_fn=embedding_fn,
            )
        )
        if q_emb is not None:
            q_norm = float(np.linalg.norm(q_emb))
            if q_norm > 0.0:
                q_emb = (q_emb / q_norm).astype(np.float32, copy=False)
                ref_embs = index.get_passage_embeddings(
                    model_name=cfg.semantic_model_name,
                    device=cfg.semantic_device,
                    embedding_fn=embedding_fn,
                )
                if ref_embs.size > 0 and ref_embs.shape[1] == q_emb.shape[0]:
                    stats["semantic_fallback_triggered"] = True
                    semantic_ran = True
                    sims = np.clip(ref_embs @ q_emb, -1.0, 1.0)
                    # Attach semantic score to existing candidates
                    for row_idx, pid in enumerate(index.passage_ids):
                        if pid in pool:
                            pool[pid]["semantic_similarity"] = round(float(sims[row_idx]), 6)
                    # Select top semantic hits meeting threshold
                    passing_idx = np.flatnonzero(sims >= cfg.semantic_min_score)
                    if passing_idx.size > 0:
                        if passing_idx.size > cfg.per_stage_top_k:
                            top_local = np.argpartition(
                                sims[passing_idx], -cfg.per_stage_top_k
                            )[-cfg.per_stage_top_k :]
                            passing_idx = passing_idx[top_local]
                        passing_idx = passing_idx[np.argsort(-sims[passing_idx])]
                        stats["semantic_hits"] = int(passing_idx.size)
                        new_ids: list[str] = []
                        for row_idx in passing_idx:
                            pid = index.passage_ids[int(row_idx)]
                            is_new = pid not in pool
                            entry = _entry(pid)
                            entry["semantic_similarity"] = round(float(sims[int(row_idx)]), 6)
                            entry["sources"].add("semantic")
                            if is_new:
                                new_ids.append(pid)
                        # Fill lexical metrics only for newly surfaced semantic candidates
                        if new_ids:
                            t_scores = index.tfidf_index.score_docs(cleaned, new_ids)
                            w_scores = index.word_ngram_index.score_docs(
                                cleaned,
                                new_ids,
                                query_ngrams=q_ngrams,
                                query_unigrams=q_unigrams,
                            )
                            for pid in new_ids:
                                pool[pid]["tfidf_cosine_similarity"] = t_scores.get(pid, 0.0)
                                pool[pid]["word_ngram_similarity"] = w_scores.get(pid, 0.0)
                                if q_shingles and pid in index.lsh_index.shingles:
                                    pool[pid]["exact_jaccard"] = round(
                                        exact_jaccard(
                                            q_shingles, index.lsh_index.shingles[pid]
                                        ),
                                        6,
                                    )

    # Compute justified hybrid score, filter, and rank deterministically
    ranked: list[dict[str, Any]] = []
    for pid, item in pool.items():
        sem_val = item["semantic_similarity"]
        ex_val = item["exact_jaccard"]
        h_score = _compute_hybrid_score(
            estimated_jaccard=item["estimated_jaccard"],
            exact_jacc=ex_val,
            word_ngram_sim=item["word_ngram_similarity"],
            tfidf_sim=item["tfidf_cosine_similarity"],
            semantic_sim=sem_val if semantic_ran else None,
            config=cfg,
        )
        passes_floor = (
            h_score >= cfg.min_hybrid_score
            or (sem_val is not None and sem_val >= cfg.semantic_min_score)
            or (ex_val is not None and ex_val >= cfg.strong_lsh_jaccard_threshold)
        )
        if not passes_floor:
            continue
        ranked.append(
            {
                "doc_id": pid,
                "passage_id": pid,
                "hybrid_score": round(h_score, 6),
                "estimated_jaccard": item["estimated_jaccard"],
                "exact_jaccard": ex_val,
                "word_ngram_similarity": round(float(item["word_ngram_similarity"]), 6),
                "tfidf_cosine_similarity": round(float(item["tfidf_cosine_similarity"]), 6),
                "semantic_similarity": sem_val,
                "sources": sorted(item["sources"]),
            }
        )

    ranked.sort(
        key=lambda c: (
            -c["hybrid_score"],
            -(c["semantic_similarity"] if c["semantic_similarity"] is not None else 0.0),
            -c["tfidf_cosine_similarity"],
            -c["word_ngram_similarity"],
            c["passage_id"],
        )
    )
    ranked = ranked[: cfg.max_candidates_per_sentence]
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked, stats


def load_available_models(models_dir: Path | str | None = None) -> dict[str, Any]:
    """Load available trained model bundles; missing bundles remain optional."""
    root = Path(models_dir) if models_dir else Path(__file__).resolve().parents[1] / "models"
    bundles: dict[str, Any] = {}
    for name in ("plagiarism_classifier", "paraphrase_classifier"):
        bundle_path = root / f"{name}_bundle.joblib"
        if bundle_path.exists():
            try:
                bundle = load_model_bundle(bundle_path)
            except (OSError, EOFError, ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Could not load trained model bundle {bundle_path.name}: {exc}"
                ) from exc
            required_keys = {"pipeline", "tfidf_vectorizer", "label_encoder", "config"}
            missing_keys = sorted(required_keys.difference(bundle))
            if missing_keys:
                raise RuntimeError(
                    f"Trained model bundle {bundle_path.name} is incomplete; "
                    f"missing keys: {', '.join(missing_keys)}"
                )
            bundles[name] = bundle
    return bundles


def _build_reference_passages(
    reference_documents: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    passages: dict[str, str] = {}
    passage_metadata: dict[str, dict[str, str]] = {}
    for document in reference_documents:
        reference_id = str(document.get("id", ""))
        name = str(document.get("filename", "Reference document"))
        content = str(document.get("content", ""))
        if not reference_id or not content.strip():
            continue
        # Segment before whitespace normalization so paragraph boundaries survive.
        sentences = split_sentences(content)
        if not sentences:
            sentences = [clean_text(content)]
        for index, sentence in enumerate(sentences):
            passage_id = f"{reference_id}::{index}"
            passages[passage_id] = sentence
            passage_metadata[passage_id] = {
                "reference_id": reference_id,
                "reference_name": name,
            }
    return passages, passage_metadata


def _candidate_ids_legacy(
    sentence: str,
    passages: Mapping[str, str],
    lsh_index: Any,
    *,
    max_exhaustive_passages: int = _MAX_EXHAUSTIVE_PASSAGES,
    max_candidates_per_sentence: int = _MAX_CANDIDATES_PER_SENTENCE,
) -> tuple[list[dict[str, Any]], int]:
    """Original retrieval logic retained for regression comparisons and benchmarks."""
    retrieved = retrieve_candidates(
        sentence,
        lsh_index,
        top_k=max_candidates_per_sentence,
        include_exact_jaccard=True,
    )
    retrieved_by_id = {str(candidate["doc_id"]): candidate for candidate in retrieved}
    lsh_hit_count = len(retrieved_by_id)
    selected = set(retrieved_by_id)
    if len(passages) <= max_exhaustive_passages:
        selected.update(passages)
    else:
        # LSH is approximate. Always merge a bounded lexical shortlist for large
        # libraries so partial, unrelated LSH hits cannot suppress a missed match.
        lexical_ranked = sorted(
            passages,
            key=lambda passage_id: (
                -compute_word_ngram_similarity(sentence, passages[passage_id]),
                passage_id,
            ),
        )
        selected.update(lexical_ranked[:max_candidates_per_sentence])
    ranked = sorted(
        selected,
        key=lambda passage_id: (
            -compute_word_ngram_similarity(sentence, passages[passage_id]),
            passage_id,
        ),
    )[:max_candidates_per_sentence]
    candidates = [
        {
            "passage_id": passage_id,
            "estimated_jaccard": retrieved_by_id.get(passage_id, {}).get(
                "estimated_jaccard"
            ),
            "exact_jaccard": retrieved_by_id.get(passage_id, {}).get("exact_jaccard"),
        }
        for passage_id in ranked
    ]
    return candidates, lsh_hit_count


def _candidate_ids(
    sentence: str,
    passages: Mapping[str, str],
    lsh_or_hybrid_index: Any,
    *,
    config: HybridRetrievalConfig | None = None,
    embedding_fn: EmbeddingFn | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Retrieve ranked candidate passages using HybridRetrievalIndex or legacy LSH index."""
    if isinstance(lsh_or_hybrid_index, HybridRetrievalIndex):
        candidates, stats = retrieve_hybrid_candidates(
            sentence,
            lsh_or_hybrid_index,
            config=config,
            embedding_fn=embedding_fn,
        )
        return candidates, int(stats["lsh_hits"])
    return _candidate_ids_legacy(sentence, passages, lsh_or_hybrid_index)


def _prediction_is_positive(
    prediction: Mapping[str, Any] | None,
    positive_labels: set[str],
    probability_key: str,
) -> bool:
    if prediction is None:
        return False
    label = str(prediction.get("prediction", "")).casefold()
    probability = prediction.get(probability_key)
    return label in positive_labels or (
        probability is not None and float(probability) >= 0.5
    )


def _category_for_pair(
    features: Mapping[str, Any],
    exact_match: Mapping[str, Any],
    plagiarism_prediction: Mapping[str, Any] | None,
    paraphrase_prediction: Mapping[str, Any] | None,
) -> str:
    if exact_match["is_exact_match"]:
        return "exact match"

    word_similarity = float(features["word_ngram_similarity"])
    tfidf_similarity = float(features["tfidf_cosine_similarity"])
    semantic_similarity = float(features["sbert_similarity"])
    plagiarism_flag = _prediction_is_positive(
        plagiarism_prediction, {"plagiarism", "positive", "1"}, "plagiarism_probability"
    )
    paraphrase_flag = _prediction_is_positive(
        paraphrase_prediction, {"paraphrase", "positive", "1"}, "paraphrase_probability"
    )

    if (
        word_similarity >= _NEAR_WORD_NGRAM_THRESHOLD
        or tfidf_similarity >= _NEAR_TFIDF_THRESHOLD
    ):
        return "near-duplicate match"
    if (
        semantic_similarity >= _PARAPHRASE_SEMANTIC_THRESHOLD
        and word_similarity < _NEAR_WORD_NGRAM_THRESHOLD
    ) or (
        paraphrase_flag
        and semantic_similarity >= 0.55
        and word_similarity < _NEAR_WORD_NGRAM_THRESHOLD
    ):
        return "potential paraphrase"
    if plagiarism_flag:
        return "model-flagged similarity"
    return "no significant match"


def analyze_essay(
    essay_text: str,
    reference_documents: Sequence[Mapping[str, Any]],
    *,
    model_bundles: Mapping[str, Mapping[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
    retrieval_config: HybridRetrievalConfig | None = None,
    retrieval_index: HybridRetrievalIndex | None = None,
    use_hybrid_retrieval: bool = True,
    embedding_fn: EmbeddingFn | None = None,
) -> dict[str, Any]:
    """Analyze essay sentences against reference text and return structured match results.

    Similarity categories use explicit per-measure cutoffs; the document-level indicator
    is suspicious-text coverage, not an average of model scores.
    """
    analysis_start = time.perf_counter()
    # Sentence segmentation must receive the original line breaks. clean_text()
    # intentionally collapses whitespace and is therefore only used afterward.
    source_text = str(essay_text).replace("\x00", " ")
    sentences = split_sentences(source_text)
    normalized_essay = clean_text(source_text)
    if not normalized_essay or not sentences:
        raise ValueError("The essay contains no extractable text.")
    if not reference_documents:
        raise ValueError("Add at least one reference document before analysis.")
    passages, passage_metadata = _build_reference_passages(reference_documents)
    if not passages:
        raise ValueError("The reference library contains no extractable text.")

    bundles = dict(model_bundles) if model_bundles is not None else load_available_models()
    plagiarism_bundle = bundles.get("plagiarism_classifier")
    paraphrase_bundle = bundles.get("paraphrase_classifier")
    display_bundle = plagiarism_bundle or paraphrase_bundle
    sbert_model_name = str(
        (display_bundle or {}).get("config", {}).get(
            "sbert_model_name", DEFAULT_SBERT_MODEL
        )
    )

    if retrieval_config is None:
        cfg = HybridRetrievalConfig(semantic_model_name=sbert_model_name)
    else:
        cfg = retrieval_config

    def report_progress(fraction: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(fraction, stage)

    cache_hit = False
    hybrid_index: HybridRetrievalIndex | None = None
    legacy_index: LSHIndexBundle | None = None

    if use_hybrid_retrieval:
        report_progress(0.08, "Preparing the hybrid retrieval index")
        if retrieval_index is not None:
            hybrid_index = retrieval_index
            cache_hit = True
        else:
            hybrid_index, cache_hit = build_hybrid_retrieval_index(passages, config=cfg)
        index_build_time = float(hybrid_index.build_time_sec)
        lsh_build_time = float(hybrid_index.lsh_index.build_time_sec)
    else:
        report_progress(0.08, "Building the MinHash/LSH reference index")
        legacy_index = build_lsh_index(
            passages,
            threshold=cfg.lsh_threshold,
            num_perm=cfg.num_perm,
            k=cfg.shingle_k,
            lowercase=cfg.lowercase,
            strip_punctuation=cfg.strip_punctuation,
        )
        index_build_time = float(legacy_index.build_time_sec)
        lsh_build_time = float(legacy_index.build_time_sec)

    pair_rows: list[dict[str, Any]] = []
    total_lsh_candidates = 0
    total_hybrid_candidates = 0
    lexical_fallback_triggers = 0
    semantic_fallback_triggers = 0
    retrieval_start = time.perf_counter()

    for sentence_index, sentence in enumerate(sentences):
        if use_hybrid_retrieval and hybrid_index is not None:
            cands, q_stats = retrieve_hybrid_candidates(
                sentence,
                hybrid_index,
                config=cfg,
                embedding_fn=embedding_fn,
            )
            lsh_hits = int(q_stats["lsh_hits"])
            if q_stats["lexical_fallback_triggered"]:
                lexical_fallback_triggers += 1
            if q_stats["semantic_fallback_triggered"]:
                semantic_fallback_triggers += 1
        else:
            assert legacy_index is not None
            cands, lsh_hits = _candidate_ids_legacy(
                sentence,
                passages,
                legacy_index,
                max_candidates_per_sentence=cfg.max_candidates_per_sentence,
            )
        total_lsh_candidates += lsh_hits
        total_hybrid_candidates += len(cands)
        for candidate in cands:
            passage_id = candidate["passage_id"]
            pair_rows.append(
                {
                    "sentence_index": sentence_index,
                    "submitted_sentence": sentence,
                    "passage_id": passage_id,
                    "reference_text": passages[passage_id],
                    "minhash_estimated_jaccard": candidate.get("estimated_jaccard"),
                    "minhash_exact_jaccard": candidate.get("exact_jaccard"),
                    "hybrid_retrieval_score": candidate.get("hybrid_score"),
                    "retrieval_sources": candidate.get("sources"),
                }
            )
        if sentence_index % 20 == 0:
            report_progress(
                0.1 + 0.25 * (sentence_index + 1) / max(len(sentences), 1),
                "Retrieving candidate passages",
            )

    retrieval_time_sec = time.perf_counter() - retrieval_start
    n_sentences = max(len(sentences), 1)
    n_passages = max(len(passages), 1)
    avg_lsh_candidates = total_lsh_candidates / n_sentences
    avg_hybrid_candidates = total_hybrid_candidates / n_sentences
    lsh_reduction_pct = max(0.0, 100.0 * (1.0 - (avg_lsh_candidates / n_passages)))
    hybrid_reduction_pct = max(0.0, 100.0 * (1.0 - (avg_hybrid_candidates / n_passages)))
    retrieval_stats = {
        "retrieval_mode": "hybrid" if use_hybrid_retrieval else "legacy_lsh",
        "total_reference_passages": len(passages),
        "total_lsh_candidates": total_lsh_candidates,
        "avg_lsh_candidates_per_sentence": round(avg_lsh_candidates, 2),
        "lsh_candidate_reduction_pct": round(lsh_reduction_pct, 2),
        "total_hybrid_candidates": total_hybrid_candidates,
        "avg_hybrid_candidates_per_sentence": round(avg_hybrid_candidates, 2),
        "hybrid_candidate_reduction_pct": round(hybrid_reduction_pct, 2),
        "lexical_fallback_triggers": lexical_fallback_triggers,
        "semantic_fallback_triggers": semantic_fallback_triggers,
        "cache_hit": cache_hit,
        "evaluated_pairs": len(pair_rows),
        "lsh_index_build_time_sec": round(lsh_build_time, 4),
        "index_build_time_sec": round(index_build_time, 4),
        "retrieval_time_sec": round(retrieval_time_sec, 4),
        "avg_retrieval_time_ms": round((retrieval_time_sec / n_sentences) * 1000.0, 3),
    }

    if not pair_rows:
        results = [
            {
                "sentence_index": idx,
                "submitted_sentence": sentence,
                "matched_passage": "",
                "reference_id": None,
                "reference_name": None,
                "category": "no significant match",
                "similarity_measurements": {
                    "word_ngram_similarity": 0.0,
                    "char_ngram_similarity": 0.0,
                    "tfidf_cosine_similarity": 0.0,
                    "sbert_similarity": 0.0,
                    "exact_match_indicator": 0.0,
                },
                "classifier_predictions": {},
            }
            for idx, sentence in enumerate(sentences)
        ]
        elapsed_sec = round(time.perf_counter() - analysis_start, 3)
        return {
            "sentences": results,
            "summary": summarize_analysis(results, normalized_essay),
            "reference_document_count": len(reference_documents),
            "candidate_passage_count": len(passages),
            "retrieval_stats": retrieval_stats,
            "processing_time_sec": elapsed_sec,
            "classifier_availability": {
                "plagiarism_classifier": plagiarism_bundle is not None,
                "paraphrase_classifier": paraphrase_bundle is not None,
            },
        }

    pairs = [
        (row["submitted_sentence"], row["reference_text"]) for row in pair_rows
    ]
    report_progress(0.4, "Calculating lexical and Sentence-BERT similarities")

    vectorizers = {
        "plagiarism_classifier": (
            plagiarism_bundle.get("tfidf_vectorizer") if plagiarism_bundle else None
        ),
        "paraphrase_classifier": (
            paraphrase_bundle.get("tfidf_vectorizer") if paraphrase_bundle else None
        ),
    }

    display_vectorizer = (
        vectorizers["plagiarism_classifier"]
        if vectorizers["plagiarism_classifier"] is not None
        else vectorizers["paraphrase_classifier"]
    )
    # Compute shared SBERT + lexical + exact features once to avoid duplicate SBERT encodes
    base_features = extract_pair_features(
        pairs,
        vectorizer=display_vectorizer,
        sbert_model_name=sbert_model_name,
    )
    texts_a = [pair[0] for pair in pairs]
    texts_b = [pair[1] for pair in pairs]

    feature_frames: dict[str, pd.DataFrame] = {"display": base_features}
    for key, bundle in (
        ("plagiarism_classifier", plagiarism_bundle),
        ("paraphrase_classifier", paraphrase_bundle),
    ):
        if bundle is None:
            continue
        vec = vectorizers[key]
        if vec is display_vectorizer:
            feature_frames[key] = base_features
        else:
            bundle_frame = base_features.copy()
            bundle_frame["tfidf_cosine_similarity"] = compute_tfidf_cosine_batch(
                texts_a, texts_b, vectorizer=vec
            )
            feature_frames[key] = bundle_frame[FEATURE_COLUMNS]

    predictions: dict[str, list[dict[str, Any] | None]] = {}
    for key, bundle in (
        ("plagiarism_classifier", plagiarism_bundle),
        ("paraphrase_classifier", paraphrase_bundle),
    ):
        if bundle is None:
            predictions[key] = [None] * len(pair_rows)
            continue
        model_predictions = predict_similarity_type(
            feature_frames[key],
            model_bundle=bundle,
        )
        if isinstance(model_predictions, dict):
            model_predictions = [model_predictions]
        predictions[key] = list(model_predictions)

    report_progress(0.78, "Classifying and selecting the strongest source per sentence")
    best_by_sentence: dict[int, tuple[tuple[int, float], dict[str, Any]]] = {}
    category_priority = {
        "exact match": 3,
        "near-duplicate match": 2,
        "potential paraphrase": 1,
        "model-flagged similarity": 1,
        "no significant match": 0,
    }

    for pair_index, row in enumerate(pair_rows):
        feature_row = feature_frames["display"].iloc[pair_index].to_dict()
        measurements: dict[str, float] = {
            str(key): float(value) for key, value in feature_row.items()
        }
        for key in (
            "minhash_estimated_jaccard",
            "minhash_exact_jaccard",
            "hybrid_retrieval_score",
        ):
            if row[key] is not None:
                measurements[key] = float(row[key])
        exact_result = find_exact_match(
            row["submitted_sentence"], row["reference_text"]
        )
        if exact_result["is_exact_match"]:
            measurements["exact_match_indicator"] = 1.0
        classifier_predictions = {
            key: predictions[key][pair_index]
            for key in predictions
            if predictions[key][pair_index] is not None
        }
        category = _category_for_pair(
            measurements,
            exact_result,
            classifier_predictions.get("plagiarism_classifier"),
            classifier_predictions.get("paraphrase_classifier"),
        )
        metadata = passage_metadata[row["passage_id"]]
        match = {
            "sentence_index": row["sentence_index"],
            "submitted_sentence": row["submitted_sentence"],
            "matched_passage": (
                exact_result["matched_passage"]
                if exact_result["is_exact_match"]
                else row["reference_text"]
            ),
            "reference_id": metadata["reference_id"],
            "reference_name": metadata["reference_name"],
            "category": category,
            "similarity_measurements": measurements,
            "classifier_predictions": classifier_predictions,
        }
        lexical_strength = max(
            measurements["word_ngram_similarity"],
            measurements["tfidf_cosine_similarity"],
        )
        strength = (
            category_priority[category],
            measurements["sbert_similarity"]
            if category == "potential paraphrase"
            else lexical_strength,
        )
        current = best_by_sentence.get(row["sentence_index"])
        if current is None or strength > current[0]:
            best_by_sentence[row["sentence_index"]] = (strength, match)

    results = [
        best_by_sentence.get(index, ((0, 0.0), {
            "sentence_index": index,
            "submitted_sentence": sentence,
            "matched_passage": "",
            "reference_id": None,
            "reference_name": None,
            "category": "no significant match",
            "similarity_measurements": {
                "word_ngram_similarity": 0.0,
                "char_ngram_similarity": 0.0,
                "tfidf_cosine_similarity": 0.0,
                "sbert_similarity": 0.0,
                "exact_match_indicator": 0.0,
            },
            "classifier_predictions": {},
        }))[1]
        for index, sentence in enumerate(sentences)
    ]
    report_progress(1.0, "Analysis complete")
    elapsed_sec = round(time.perf_counter() - analysis_start, 3)
    return {
        "sentences": results,
        "summary": summarize_analysis(results, normalized_essay),
        "reference_document_count": len(reference_documents),
        "candidate_passage_count": len(passages),
        "retrieval_stats": retrieval_stats,
        "processing_time_sec": elapsed_sec,
        "classifier_availability": {
            "plagiarism_classifier": plagiarism_bundle is not None,
            "paraphrase_classifier": paraphrase_bundle is not None,
        },
    }
