"""Semantic similarity detection and pairwise feature extraction for PlagiSense AI.

Module 4 (Part 1):
- Task 1: Pretrained Sentence-BERT (`all-MiniLM-L6-v2`) embedding generation and
  cosine semantic similarity calculation (`generate_embeddings`, `calculate_semantic_similarity`).
- Task 2: Structured 5-feature extraction combining lexical, character, TF-IDF,
  Sentence-BERT semantic similarity, and exact-match indicators.
- Integration with Module 3: Ranks retrieved LSH candidate passages by semantic similarity.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"

FEATURE_COLUMNS = [
    "tfidf_cosine_similarity",
    "word_ngram_similarity",
    "char_ngram_similarity",
    "sbert_similarity",
    "exact_match_indicator",
]

_WORD_RE = re.compile(r"\w+")
_WHITESPACE_RE = re.compile(r"\s+")
_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}


def _clean_for_similarity(text: Any) -> str:
    """Normalize Unicode and collapse whitespace for consistent similarity computation."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    return _WHITESPACE_RE.sub(" ", s).strip()


def load_sbert_model(
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
) -> Any:
    """Load and cache a SentenceTransformer model by name."""
    cache_key = (model_name, device)
    if cache_key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[cache_key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[cache_key]


def generate_embeddings(
    sentences: str | Sequence[str] | Iterable[str],
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 32,
    normalize_embeddings: bool = True,
    show_progress_bar: bool = False,
    device: str | None = None,
) -> np.ndarray:
    """Generate Sentence-BERT embeddings for a single sentence or sequence of sentences.

    Returns:
        1D `np.ndarray` of shape `(dim,)` when given a single `str`, or
        2D `np.ndarray` of shape `(n_sentences, dim)` when given a sequence/iterable.
    """
    model = load_sbert_model(model_name=model_name, device=device)

    if isinstance(sentences, str):
        cleaned = _clean_for_similarity(sentences)
        if not cleaned:
            dim = int(model.get_sentence_embedding_dimension())
            return np.zeros(dim, dtype=np.float32)
        emb = model.encode(
            cleaned,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)

    sent_list = [_clean_for_similarity(s) for s in sentences]
    if not sent_list:
        dim = int(model.get_sentence_embedding_dimension())
        return np.empty((0, dim), dtype=np.float32)

    emb = model.encode(
        sent_list,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
    )
    return np.asarray(emb, dtype=np.float32)


def cosine_similarity_from_embeddings(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D embedding vectors."""
    norm_a = float(np.linalg.norm(emb_a))
    norm_b = float(np.linalg.norm(emb_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = float(np.dot(emb_a, emb_b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def calculate_semantic_similarity(
    text1: str,
    text2: str,
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
) -> float:
    """Calculate Sentence-BERT cosine similarity between two texts."""
    c1 = _clean_for_similarity(text1)
    c2 = _clean_for_similarity(text2)
    if not c1 or not c2:
        return 0.0
    embs = generate_embeddings(
        [c1, c2],
        model_name=model_name,
        normalize_embeddings=True,
        show_progress_bar=False,
        device=device,
    )
    return float(np.clip(np.dot(embs[0], embs[1]), -1.0, 1.0))


def calculate_batch_semantic_similarity(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 64,
    show_progress_bar: bool = False,
    device: str | None = None,
) -> np.ndarray:
    """Compute pairwise SBERT cosine similarities, deduplicating repeated texts for speed."""
    if len(texts_a) != len(texts_b):
        raise ValueError(
            f"texts_a ({len(texts_a)}) and texts_b ({len(texts_b)}) must have equal length."
        )
    if len(texts_a) == 0:
        return np.empty(0, dtype=np.float32)

    cleaned_a = [_clean_for_similarity(t) for t in texts_a]
    cleaned_b = [_clean_for_similarity(t) for t in texts_b]

    unique_non_empty = sorted({t for t in (*cleaned_a, *cleaned_b) if t})
    if not unique_non_empty:
        return np.zeros(len(texts_a), dtype=np.float32)

    embs = generate_embeddings(
        unique_non_empty,
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
        device=device,
    )
    idx_map = {txt: i for i, txt in enumerate(unique_non_empty)}

    sims = np.zeros(len(texts_a), dtype=np.float32)
    for i, (ta, tb) in enumerate(zip(cleaned_a, cleaned_b)):
        if ta and tb:
            sim = float(np.dot(embs[idx_map[ta]], embs[idx_map[tb]]))
            sims[i] = float(np.clip(sim, -1.0, 1.0))
    return sims


def rank_candidates_by_semantics(
    query_text: str,
    candidates: Mapping[str, str] | Sequence[Mapping[str, Any]],
    *,
    text_lookup: Mapping[str, str] | None = None,
    model_name: str = DEFAULT_SBERT_MODEL,
    top_k: int | None = None,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Compare a submitted text with retrieved LSH candidate passages via Sentence-BERT.

    Accepts either a `{doc_id: text}` mapping or Module 3 `retrieve_candidates()` output
    (paired with `text_lookup={doc_id: text}`).
    """
    q_clean = _clean_for_similarity(query_text)
    if not q_clean:
        return []

    items: list[dict[str, Any]] = []
    if isinstance(candidates, Mapping):
        for doc_id, doc_txt in candidates.items():
            items.append({"doc_id": str(doc_id), "text": _clean_for_similarity(doc_txt)})
    else:
        for cand in candidates:
            doc_id = str(cand["doc_id"])
            raw_txt = cand.get("text")
            if raw_txt is None and text_lookup is not None:
                raw_txt = text_lookup.get(doc_id, "")
            entry = {k: v for k, v in cand.items() if k != "text"}
            entry["doc_id"] = doc_id
            entry["text"] = _clean_for_similarity(raw_txt)
            items.append(entry)

    valid_items = [it for it in items if it["text"]]
    if not valid_items:
        return []

    all_texts = [q_clean] + [it["text"] for it in valid_items]
    embs = generate_embeddings(
        all_texts,
        model_name=model_name,
        normalize_embeddings=True,
        show_progress_bar=False,
        device=device,
    )
    q_emb = embs[0]
    cand_embs = embs[1:]

    ranked: list[dict[str, Any]] = []
    for it, c_emb in zip(valid_items, cand_embs):
        sem_sim = float(np.clip(np.dot(q_emb, c_emb), -1.0, 1.0))
        out_item = {k: v for k, v in it.items() if k != "text"}
        out_item["semantic_similarity"] = round(sem_sim, 6)
        ranked.append(out_item)

    ranked.sort(key=lambda r: (-r["semantic_similarity"], r["doc_id"]))
    if top_k is not None:
        ranked = ranked[:top_k]
    for idx, entry in enumerate(ranked, start=1):
        entry["semantic_rank"] = idx
    return ranked


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union_size = len(a | b)
    return float(len(a & b) / union_size) if union_size > 0 else 0.0


def compute_word_ngram_similarity(text_a: str, text_b: str, n: int = 2) -> float:
    """Compute Jaccard similarity over lowercased word n-grams."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    wa = _WORD_RE.findall(_clean_for_similarity(text_a).lower())
    wb = _WORD_RE.findall(_clean_for_similarity(text_b).lower())
    if len(wa) < n or len(wb) < n:
        return _jaccard(set(wa), set(wb))
    ng_a = {" ".join(wa[i : i + n]) for i in range(len(wa) - n + 1)}
    ng_b = {" ".join(wb[i : i + n]) for i in range(len(wb) - n + 1)}
    return _jaccard(ng_a, ng_b)


def compute_char_ngram_similarity(text_a: str, text_b: str, n: int = 4) -> float:
    """Compute Jaccard similarity over lowercased character n-grams."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    ca = _clean_for_similarity(text_a).lower()
    cb = _clean_for_similarity(text_b).lower()
    if len(ca) < n or len(cb) < n:
        return 1.0 if ca and ca == cb else 0.0
    ng_a = {ca[i : i + n] for i in range(len(ca) - n + 1)}
    ng_b = {cb[i : i + n] for i in range(len(cb) - n + 1)}
    return _jaccard(ng_a, ng_b)


def compute_exact_match_indicator(
    text_a: str,
    text_b: str,
    min_substring_words: int = 8,
) -> float:
    """Return 1.0 if texts match identically (normalized) or share a long exact word span."""
    ca = _clean_for_similarity(text_a).lower()
    cb = _clean_for_similarity(text_b).lower()
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0

    wa = _WORD_RE.findall(ca)
    wb = _WORD_RE.findall(cb)
    if len(wa) < min_substring_words or len(wb) < min_substring_words:
        return 0.0

    if len(wa) > len(wb):
        wa, wb = wb, wa
    shorter_ngrams = {
        " ".join(wa[i : i + min_substring_words])
        for i in range(len(wa) - min_substring_words + 1)
    }
    for j in range(len(wb) - min_substring_words + 1):
        if " ".join(wb[j : j + min_substring_words]) in shorter_ngrams:
            return 1.0
    return 0.0


def fit_tfidf_vectorizer(
    texts: Iterable[str],
    *,
    max_features: int = 25000,
    ngram_range: tuple[int, int] = (1, 2),
) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer strictly on training texts to avoid test leakage."""
    cleaned = [_clean_for_similarity(t) for t in texts]
    non_empty = [t for t in cleaned if t]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
    )
    vectorizer.fit(non_empty if non_empty else ["placeholder"])
    return vectorizer


def compute_tfidf_cosine_batch(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    vectorizer: TfidfVectorizer | None = None,
) -> np.ndarray:
    """Compute pairwise TF-IDF cosine similarity for aligned text sequences."""
    if len(texts_a) != len(texts_b):
        raise ValueError("texts_a and texts_b must have equal length.")
    if len(texts_a) == 0:
        return np.empty(0, dtype=np.float32)

    ca = [_clean_for_similarity(t) for t in texts_a]
    cb = [_clean_for_similarity(t) for t in texts_b]

    if vectorizer is None:
        sims = np.zeros(len(ca), dtype=np.float32)
        for i, (ta, tb) in enumerate(zip(ca, cb)):
            if not ta or not tb:
                continue
            vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
            try:
                mat = vec.fit_transform([ta, tb])
                sims[i] = float((mat[0].multiply(mat[1])).sum())
            except ValueError:
                sims[i] = 0.0
        return sims

    mat_a = vectorizer.transform(ca)
    mat_b = vectorizer.transform(cb)
    # TfidfVectorizer outputs L2-normalized rows by default, so dot product == cosine similarity
    dots = np.asarray(mat_a.multiply(mat_b).sum(axis=1)).ravel()
    return np.clip(dots, 0.0, 1.0).astype(np.float32)


def extract_pair_features(
    pairs: pd.DataFrame | Sequence[tuple[str, str]],
    *,
    vectorizer: TfidfVectorizer | None = None,
    sbert_model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 64,
    show_progress_bar: bool = False,
    device: str | None = None,
    text_a_col: str | None = None,
    text_b_col: str | None = None,
) -> pd.DataFrame:
    """Build the structured 5-feature matrix for ML classification.

    Features returned in `FEATURE_COLUMNS`:
        1. `tfidf_cosine_similarity`
        2. `word_ngram_similarity`
        3. `char_ngram_similarity`
        4. `sbert_similarity`
        5. `exact_match_indicator`
    """
    if isinstance(pairs, pd.DataFrame):
        if text_a_col is None:
            text_a_col = "text_a_norm" if "text_a_norm" in pairs.columns else "text_a"
        if text_b_col is None:
            text_b_col = "text_b_norm" if "text_b_norm" in pairs.columns else "text_b"
        texts_a = ["" if pd.isna(x) else str(x) for x in pairs[text_a_col]]
        texts_b = ["" if pd.isna(x) else str(x) for x in pairs[text_b_col]]
    else:
        pair_list = list(pairs)
        texts_a = ["" if a is None else str(a) for a, _ in pair_list]
        texts_b = ["" if b is None else str(b) for _, b in pair_list]

    tfidf_sims = compute_tfidf_cosine_batch(texts_a, texts_b, vectorizer=vectorizer)
    sbert_sims = calculate_batch_semantic_similarity(
        texts_a,
        texts_b,
        model_name=sbert_model_name,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        device=device,
    )
    word_sims = np.array(
        [compute_word_ngram_similarity(a, b, n=2) for a, b in zip(texts_a, texts_b)],
        dtype=np.float32,
    )
    char_sims = np.array(
        [compute_char_ngram_similarity(a, b, n=4) for a, b in zip(texts_a, texts_b)],
        dtype=np.float32,
    )
    exact_flags = np.array(
        [compute_exact_match_indicator(a, b) for a, b in zip(texts_a, texts_b)],
        dtype=np.float32,
    )

    return pd.DataFrame(
        {
            "tfidf_cosine_similarity": tfidf_sims,
            "word_ngram_similarity": word_sims,
            "char_ngram_similarity": char_sims,
            "sbert_similarity": sbert_sims,
            "exact_match_indicator": exact_flags,
        }
    )[FEATURE_COLUMNS]
