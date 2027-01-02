"""Semantic similarity detection and pairwise feature extraction for PlagiSense AI.

Module 4 (Part 1):
- Task 1: Pretrained Sentence-BERT (`all-MiniLM-L6-v2`) embedding generation and
  cosine semantic similarity calculation (`generate_embeddings`, `calculate_semantic_similarity`).
- Task 2: Structured 5-feature extraction combining lexical, character, TF-IDF,
  Sentence-BERT semantic similarity, and exact-match indicators.
- Integration with Module 3: Ranks retrieved LSH candidate passages by semantic similarity.

Enhancements:
- Verifies loaded model identity/embedding dimension (`all-MiniLM-L6-v2` -> 384 dims,
  256 max WordPiece tokens; unchanged to preserve compatibility with trained classifiers).
- Thread-safe bounded LRU embedding cache keyed by model/device/chunk config + content.
- Consistent handling of empty, whitespace-only, punctuation-only, short, and long inputs.
- Sentence-aware sliding-window chunking for passages exceeding the model token budget,
  preventing silent truncation at token 256.
- Explicit safe L2 normalization and mathematically exact cosine similarity.
"""

from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
from collections import OrderedDict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Kept at all-MiniLM-L6-v2 because both saved classifier bundles
# (plagiarism_classifier and paraphrase_classifier) were trained on it.
DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"
EXPECTED_MODEL_DIMENSIONS: dict[str, int] = {
    "all-MiniLM-L6-v2": 384,
}
DEFAULT_MAX_CHUNK_WORDS = 150
DEFAULT_CHUNK_OVERLAP_WORDS = 30
_MAX_CACHED_EMBEDDINGS = 4096
_LONG_TEXT_HASH_THRESHOLD = 256

FEATURE_COLUMNS = [
    "tfidf_cosine_similarity",
    "word_ngram_similarity",
    "char_ngram_similarity",
    "sbert_similarity",
    "exact_match_indicator",
]

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\r?\n+")

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}

_EMBEDDING_CACHE_LOCK = threading.Lock()
_EMBEDDING_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_CACHE_HITS = 0
_CACHE_MISSES = 0


def _clean_for_similarity(text: Any) -> str:
    """Normalize Unicode and collapse whitespace for consistent similarity computation."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text)).replace("\x00", " ")
    return _WHITESPACE_RE.sub(" ", s).strip()


def _is_informative_text(cleaned_text: str) -> bool:
    """Return False for empty, whitespace-only, or punctuation-only strings."""
    return bool(cleaned_text and _WORD_RE.search(cleaned_text))


def _normalize_device(device: str | None) -> str | None:
    if device is None:
        return None
    norm = str(device).strip().lower()
    return norm or None


def _get_embedding_dim(model: Any) -> int:
    """Read embedding dimension without deprecation warnings across SBERT versions."""
    getter = getattr(model, "get_embedding_dimension", None)
    if callable(getter):
        return int(getter())
    return int(model.get_sentence_embedding_dimension())


def _text_cache_key(cleaned_text: str) -> str:
    if len(cleaned_text) <= _LONG_TEXT_HASH_THRESHOLD:
        return cleaned_text
    return "sha256:" + hashlib.sha256(cleaned_text.encode("utf-8", errors="replace")).hexdigest()


def clear_embedding_cache() -> None:
    """Clear all cached text/chunk embeddings and reset hit/miss counters."""
    global _CACHE_HITS, _CACHE_MISSES
    with _EMBEDDING_CACHE_LOCK:
        _EMBEDDING_CACHE.clear()
        _CACHE_HITS = 0
        _CACHE_MISSES = 0


def get_embedding_cache_stats() -> dict[str, Any]:
    """Return embedding cache occupancy and hit/miss metrics."""
    with _EMBEDDING_CACHE_LOCK:
        total = _CACHE_HITS + _CACHE_MISSES
        return {
            "hits": _CACHE_HITS,
            "misses": _CACHE_MISSES,
            "size": len(_EMBEDDING_CACHE),
            "max_size": _MAX_CACHED_EMBEDDINGS,
            "hit_rate": round(_CACHE_HITS / total, 4) if total > 0 else 0.0,
        }


def _cache_get(key: tuple[Any, ...]) -> np.ndarray | None:
    global _CACHE_HITS, _CACHE_MISSES
    with _EMBEDDING_CACHE_LOCK:
        vec = _EMBEDDING_CACHE.get(key)
        if vec is not None:
            _EMBEDDING_CACHE.move_to_end(key)
            _CACHE_HITS += 1
            return vec
        _CACHE_MISSES += 1
        return None


def _cache_put(key: tuple[Any, ...], vec: np.ndarray) -> None:
    arr = np.asarray(vec, dtype=np.float32).copy()
    arr.setflags(write=False)
    with _EMBEDDING_CACHE_LOCK:
        _EMBEDDING_CACHE[key] = arr
        _EMBEDDING_CACHE.move_to_end(key)
        while len(_EMBEDDING_CACHE) > _MAX_CACHED_EMBEDDINGS:
            _EMBEDDING_CACHE.popitem(last=False)


def verify_sbert_model(model: Any, model_name: str) -> dict[str, Any]:
    """Verify loaded SentenceTransformer metadata against known expected dimensions."""
    dim = _get_embedding_dim(model)
    max_seq = int(getattr(model, "max_seq_length", 0) or 0)
    device = str(getattr(model, "device", "unknown"))
    expected_dim = EXPECTED_MODEL_DIMENSIONS.get(model_name)
    if expected_dim is not None and dim != expected_dim:
        raise RuntimeError(
            f"Loaded model {model_name!r} returned embedding dimension {dim}, "
            f"expected {expected_dim}."
        )
    return {
        "model_name": model_name,
        "embedding_dimension": dim,
        "max_seq_length": max_seq,
        "device": device,
        "verified": expected_dim is None or dim == expected_dim,
    }


def load_sbert_model(
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
    *,
    verify: bool = True,
) -> Any:
    """Load, verify, and cache a SentenceTransformer model by name.

    Attempts `local_files_only=True` first to avoid unnecessary Hub retries when
    weights are already cached locally, falling back to standard loading otherwise.
    """
    resolved_name = str(model_name or "").strip()
    if not resolved_name:
        raise ValueError("model_name must be a non-empty string.")
    norm_device = _normalize_device(device)
    cache_key = (resolved_name, norm_device)

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(
            resolved_name, device=norm_device, local_files_only=True
        )
    except Exception:
        model = SentenceTransformer(resolved_name, device=norm_device)

    if verify:
        verify_sbert_model(model, resolved_name)

    with _MODEL_LOCK:
        existing = _MODEL_CACHE.get(cache_key)
        if existing is not None:
            return existing
        _MODEL_CACHE[cache_key] = model
    return model


def get_model_info(
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
) -> dict[str, Any]:
    """Return verified metadata for the configured Sentence-BERT model."""
    model = load_sbert_model(model_name=model_name, device=device, verify=True)
    return verify_sbert_model(model, str(model_name).strip())


def normalize_embeddings_l2(embeddings: np.ndarray) -> np.ndarray:
    """Safely L2-normalize 1D or 2D embedding arrays; zero/non-finite rows stay zero."""
    arr = np.nan_to_num(
        np.asarray(embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = np.where(norms == 0.0, 0.0, arr / safe_norms)
    return normalized.astype(np.float32, copy=False)


def chunk_text_for_embedding(
    text: Any,
    *,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split long passages into overlapping sentence-aware chunks within token budget.

    Normal sentences and short passages (<= `max_words`) are returned as a single chunk
    unchanged so classifier feature distributions remain exact.
    """
    if max_words < 1:
        raise ValueError(f"max_words must be >= 1, got {max_words}")
    if not (0 <= overlap_words < max_words):
        raise ValueError(
            f"overlap_words must satisfy 0 <= overlap_words < max_words ({max_words}), "
            f"got {overlap_words}"
        )
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    raw = unicodedata.normalize("NFKC", str(text)).replace("\x00", " ")
    cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
    if not _is_informative_text(cleaned):
        return []

    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned]

    # Split on natural sentence/line boundaries first
    segments = [
        _WHITESPACE_RE.sub(" ", seg).strip()
        for seg in _SENTENCE_BOUNDARY_RE.split(raw)
        if _is_informative_text(_WHITESPACE_RE.sub(" ", seg).strip())
    ]
    if not segments:
        segments = [cleaned]

    # Expand any single segment that exceeds max_words via sliding word window
    stride = max(1, max_words - overlap_words)
    atomic_segments: list[str] = []
    for seg in segments:
        seg_words = seg.split()
        if len(seg_words) <= max_words:
            atomic_segments.append(seg)
        else:
            for start in range(0, len(seg_words), stride):
                piece = " ".join(seg_words[start : start + max_words])
                if piece:
                    atomic_segments.append(piece)
                if start + max_words >= len(seg_words):
                    break

    chunks: list[str] = []
    current_words: list[str] = []
    for seg in atomic_segments:
        seg_words = seg.split()
        if not current_words:
            current_words = list(seg_words)
            continue
        if len(current_words) + len(seg_words) <= max_words:
            current_words.extend(seg_words)
        else:
            chunks.append(" ".join(current_words))
            if overlap_words > 0:
                carry = current_words[-overlap_words:]
                if len(carry) + len(seg_words) <= max_words:
                    current_words = carry + seg_words
                else:
                    # Keep as much overlap as fits while preserving the new segment
                    keep = max(0, max_words - len(seg_words))
                    current_words = (carry[-keep:] if keep > 0 else []) + seg_words
            else:
                current_words = list(seg_words)

    if current_words:
        final_chunk = " ".join(current_words)
        if not chunks or chunks[-1] != final_chunk:
            chunks.append(final_chunk)
    return chunks


def _encode_raw_chunks(
    texts: Sequence[str],
    *,
    model_name: str,
    batch_size: int,
    show_progress_bar: bool,
    device: str | None,
    use_cache: bool,
) -> np.ndarray:
    """Encode individual chunks with deduplication, L2 normalization, and caching."""
    model = load_sbert_model(model_name=model_name, device=device)
    dim = _get_embedding_dim(model)
    norm_device = _normalize_device(device)
    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    out = np.zeros((len(texts), dim), dtype=np.float32)
    unique_to_positions: dict[str, list[int]] = {}
    for idx, txt in enumerate(texts):
        cleaned = _clean_for_similarity(txt)
        if not _is_informative_text(cleaned):
            continue
        unique_to_positions.setdefault(cleaned, []).append(idx)

    to_encode: list[str] = []
    for txt in unique_to_positions:
        if use_cache:
            key = (model_name, norm_device, True, "chunk", _text_cache_key(txt))
            cached = _cache_get(key)
            if cached is not None and cached.shape == (dim,):
                for pos in unique_to_positions[txt]:
                    out[pos] = cached
                continue
        to_encode.append(txt)

    if to_encode:
        encoded = model.encode(
            to_encode,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        encoded = normalize_embeddings_l2(np.asarray(encoded, dtype=np.float32))
        if encoded.ndim == 1:
            encoded = encoded.reshape(1, -1)
        for txt, vec in zip(to_encode, encoded):
            if use_cache:
                key = (model_name, norm_device, True, "chunk", _text_cache_key(txt))
                _cache_put(key, vec)
            for pos in unique_to_positions[txt]:
                out[pos] = vec

    return out


def _pool_chunk_embeddings(
    chunk_embs: np.ndarray,
    chunk_texts: Sequence[str],
    *,
    normalize_embeddings: bool,
) -> np.ndarray:
    """Length-weighted mean pooling over chunk embeddings (with optional L2 norm)."""
    if chunk_embs.shape[0] == 1:
        vec = chunk_embs[0]
        return normalize_embeddings_l2(vec) if normalize_embeddings else vec.astype(np.float32)
    weights = np.array(
        [max(len(c.split()), 1) for c in chunk_texts], dtype=np.float32
    )
    weighted_sum = np.sum(chunk_embs * weights[:, None], axis=0)
    pooled = weighted_sum / float(np.sum(weights))
    if normalize_embeddings:
        return normalize_embeddings_l2(pooled)
    return np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def generate_embeddings(
    sentences: str | Sequence[str] | Iterable[str],
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 32,
    normalize_embeddings: bool = True,
    show_progress_bar: bool = False,
    device: str | None = None,
    use_cache: bool = True,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> np.ndarray:
    """Generate Sentence-BERT embeddings for a single passage or sequence of passages.

    - Empty, whitespace-only, and punctuation-only inputs consistently return zero vectors.
    - Passages longer than `max_chunk_words` are chunked with sentence-aware overlap and
      combined via length-weighted mean pooling so content past token 256 is not truncated.
    - Cached embeddings are reused across repeated calls when `use_cache=True`.

    Returns:
        1D `np.ndarray` of shape `(dim,)` when given a single `str`, or
        2D `np.ndarray` of shape `(n_sentences, dim)` when given a sequence/iterable.
    """
    resolved_model = str(model_name or "").strip()
    model = load_sbert_model(model_name=resolved_model, device=device)
    dim = _get_embedding_dim(model)
    norm_device = _normalize_device(device)

    single_input = isinstance(sentences, str)
    raw_list = [sentences] if single_input else list(sentences)
    if not raw_list:
        return np.empty((0, dim), dtype=np.float32)

    out = np.zeros((len(raw_list), dim), dtype=np.float32)
    doc_to_positions: dict[str, list[int]] = {}
    doc_chunks: dict[str, list[str]] = {}
    missing_docs: list[str] = []

    for idx, raw in enumerate(raw_list):
        cleaned = _clean_for_similarity(raw)
        if not _is_informative_text(cleaned):
            continue
        doc_key = cleaned
        if doc_key in doc_to_positions:
            doc_to_positions[doc_key].append(idx)
            continue
        doc_to_positions[doc_key] = [idx]
        if use_cache:
            c_key = (
                resolved_model,
                norm_device,
                bool(normalize_embeddings),
                max_chunk_words,
                chunk_overlap_words,
                _text_cache_key(cleaned),
            )
            cached = _cache_get(c_key)
            if cached is not None and cached.shape == (dim,):
                out[idx] = cached
                doc_chunks[doc_key] = []  # sentinel: resolved from cache
                continue
        chunks = chunk_text_for_embedding(
            raw, max_words=max_chunk_words, overlap_words=chunk_overlap_words
        )
        doc_chunks[doc_key] = chunks
        missing_docs.append(doc_key)

    # Copy cached entries to duplicate indices
    for doc_key, positions in doc_to_positions.items():
        if not doc_chunks.get(doc_key) and len(positions) > 1:
            first = out[positions[0]]
            for pos in positions[1:]:
                out[pos] = first

    if missing_docs:
        flat_chunks: list[str] = []
        slices: list[tuple[str, int, int]] = []
        for doc_key in missing_docs:
            chunks = doc_chunks[doc_key]
            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            slices.append((doc_key, start, len(flat_chunks)))

        if flat_chunks:
            chunk_embs = _encode_raw_chunks(
                flat_chunks,
                model_name=resolved_model,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                device=norm_device,
                use_cache=use_cache,
            )
            for doc_key, start, end in slices:
                if start == end:
                    continue
                pooled = _pool_chunk_embeddings(
                    chunk_embs[start:end],
                    flat_chunks[start:end],
                    normalize_embeddings=normalize_embeddings,
                )
                cleaned_doc = _clean_for_similarity(doc_key)
                if use_cache:
                    c_key = (
                        resolved_model,
                        norm_device,
                        bool(normalize_embeddings),
                        max_chunk_words,
                        chunk_overlap_words,
                        _text_cache_key(cleaned_doc),
                    )
                    _cache_put(c_key, pooled)
                for pos in doc_to_positions[doc_key]:
                    out[pos] = pooled

    if single_input:
        return out[0].copy()
    return out


def cosine_similarity_from_embeddings(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute mathematically exact cosine similarity between two 1D vectors."""
    a = np.asarray(emb_a, dtype=np.float32)
    b = np.asarray(emb_b, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            f"Embedding vectors must be 1D with matching shape, got {a.shape} and {b.shape}."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def cosine_similarity_matrix(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between two 2D embedding arrays."""
    a = normalize_embeddings_l2(np.asarray(emb_a, dtype=np.float32))
    b = normalize_embeddings_l2(np.asarray(emb_b, dtype=np.float32))
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if a.size == 0 or b.size == 0:
        return np.empty((a.shape[0], b.shape[0]), dtype=np.float32)
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Embedding dimensions must match, got {a.shape[1]} and {b.shape[1]}."
        )
    return np.clip(a @ b.T, -1.0, 1.0).astype(np.float32)


def calculate_semantic_similarity(
    text1: str,
    text2: str,
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
    use_cache: bool = True,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    long_text_strategy: str = "auto",
) -> float:
    """Calculate Sentence-BERT cosine similarity between two texts."""
    return float(
        calculate_batch_semantic_similarity(
            [text1],
            [text2],
            model_name=model_name,
            device=device,
            use_cache=use_cache,
            max_chunk_words=max_chunk_words,
            chunk_overlap_words=chunk_overlap_words,
            long_text_strategy=long_text_strategy,
        )[0]
    )


def calculate_batch_semantic_similarity(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    *,
    model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 64,
    show_progress_bar: bool = False,
    device: str | None = None,
    use_cache: bool = True,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    long_text_strategy: str = "auto",
) -> np.ndarray:
    """Compute pairwise SBERT cosine similarities with caching and long-text chunking.

    `long_text_strategy`:
    - `"auto"` (default): Standard single-vector cosine when both texts fit in one chunk;
      maximum chunk-to-chunk cosine when either text exceeds `max_chunk_words` so embedded
      copied/paraphrased passages past token 256 are detected without silent truncation.
    - `"mean"`: Length-weighted mean-pooled document cosine for all texts.
    - `"max"`: Maximum chunk-to-chunk cosine for all multi-chunk comparisons.
    """
    if len(texts_a) != len(texts_b):
        raise ValueError(
            f"texts_a ({len(texts_a)}) and texts_b ({len(texts_b)}) must have equal length."
        )
    if long_text_strategy not in {"auto", "mean", "max"}:
        raise ValueError(
            f"long_text_strategy must be 'auto', 'mean', or 'max', got {long_text_strategy!r}"
        )
    if len(texts_a) == 0:
        return np.empty(0, dtype=np.float32)

    cleaned_a = [_clean_for_similarity(t) for t in texts_a]
    cleaned_b = [_clean_for_similarity(t) for t in texts_b]

    # Fast path: use pooled doc embeddings when strategy == "mean"
    if long_text_strategy == "mean":
        unique_docs: dict[str, str] = {}
        for raw, cleaned in (*zip(texts_a, cleaned_a), *zip(texts_b, cleaned_b)):
            if _is_informative_text(cleaned) and cleaned not in unique_docs:
                unique_docs[cleaned] = "" if raw is None else str(raw)
        if not unique_docs:
            return np.zeros(len(texts_a), dtype=np.float32)
        ordered_keys = sorted(unique_docs)
        embs = generate_embeddings(
            [unique_docs[k] for k in ordered_keys],
            model_name=model_name,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            device=device,
            use_cache=use_cache,
            max_chunk_words=max_chunk_words,
            chunk_overlap_words=chunk_overlap_words,
        )
        idx_map = {k: i for i, k in enumerate(ordered_keys)}
        sims = np.zeros(len(texts_a), dtype=np.float32)
        for i, (ta, tb) in enumerate(zip(cleaned_a, cleaned_b)):
            if ta in idx_map and tb in idx_map:
                sims[i] = cosine_similarity_from_embeddings(
                    embs[idx_map[ta]], embs[idx_map[tb]]
                )
        return sims

    # Chunk-aware path ("auto" and "max"):
    # - Normal passages (<= max_chunk_words) stay 1 chunk == exact standard SBERT cosine.
    # - Long passages (> max_chunk_words) split at sentence level (bounded by max_chunk_words
    #   per chunk and falling back to overlapping word chunks if there are >64 unique sentences)
    #   so embedded copied/paraphrased sentences past token 256 are never diluted or truncated.
    def _split_for_pairwise(raw_text: Any, cleaned_text: str) -> list[str]:
        if len(cleaned_text.split()) <= max_chunk_words:
            return [cleaned_text]
        raw_str = unicodedata.normalize("NFKC", "" if raw_text is None else str(raw_text)).replace("\x00", " ")
        sent_parts = [
            _WHITESPACE_RE.sub(" ", seg).strip()
            for seg in _SENTENCE_BOUNDARY_RE.split(raw_str)
            if _is_informative_text(_WHITESPACE_RE.sub(" ", seg).strip())
        ]
        # Preserve order while deduplicating identical filler sentences
        unique_sents = list(dict.fromkeys(sent_parts))
        if 1 < len(unique_sents) <= 64:
            chunks: list[str] = []
            for sent in unique_sents:
                if len(sent.split()) <= max_chunk_words:
                    chunks.append(sent)
                else:
                    chunks.extend(
                        chunk_text_for_embedding(
                            sent,
                            max_words=max_chunk_words,
                            overlap_words=chunk_overlap_words,
                        )
                    )
            return chunks
        return chunk_text_for_embedding(
            raw_text,
            max_words=max_chunk_words,
            overlap_words=chunk_overlap_words,
        )

    chunks_by_text: dict[str, list[str]] = {}
    for raw, cleaned in (*zip(texts_a, cleaned_a), *zip(texts_b, cleaned_b)):
        if not _is_informative_text(cleaned):
            continue
        if cleaned not in chunks_by_text:
            chunks_by_text[cleaned] = _split_for_pairwise(raw, cleaned)

    if not chunks_by_text:
        return np.zeros(len(texts_a), dtype=np.float32)

    all_unique_chunks = sorted({c for chs in chunks_by_text.values() for c in chs})
    if not all_unique_chunks:
        return np.zeros(len(texts_a), dtype=np.float32)

    chunk_embs = _encode_raw_chunks(
        all_unique_chunks,
        model_name=str(model_name or "").strip(),
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        device=device,
        use_cache=use_cache,
    )
    chunk_to_idx = {c: i for i, c in enumerate(all_unique_chunks)}
    text_emb_slices: dict[str, np.ndarray] = {
        txt: chunk_embs[[chunk_to_idx[c] for c in chs]]
        for txt, chs in chunks_by_text.items()
        if chs
    }

    sims = np.zeros(len(texts_a), dtype=np.float32)
    for i, (ta, tb) in enumerate(zip(cleaned_a, cleaned_b)):
        ea = text_emb_slices.get(ta)
        eb = text_emb_slices.get(tb)
        if ea is None or eb is None:
            continue
        if ea.shape[0] == 1 and eb.shape[0] == 1:
            sims[i] = cosine_similarity_from_embeddings(ea[0], eb[0])
        else:
            mat = cosine_similarity_matrix(ea, eb)
            sims[i] = float(np.max(mat)) if mat.size > 0 else 0.0
    return sims


def rank_candidates_by_semantics(
    query_text: str,
    candidates: Mapping[str, str] | Sequence[Mapping[str, Any]],
    *,
    text_lookup: Mapping[str, str] | None = None,
    model_name: str = DEFAULT_SBERT_MODEL,
    top_k: int | None = None,
    device: str | None = None,
    use_cache: bool = True,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    long_text_strategy: str = "auto",
) -> list[dict[str, Any]]:
    """Compare a submitted text with retrieved LSH candidate passages via Sentence-BERT.

    Accepts either a `{doc_id: text}` mapping or Module 3 `retrieve_candidates()` output
    (paired with `text_lookup={doc_id: text}`).
    """
    q_clean = _clean_for_similarity(query_text)
    if not _is_informative_text(q_clean):
        return []

    items: list[dict[str, Any]] = []
    if isinstance(candidates, Mapping):
        for doc_id, doc_txt in candidates.items():
            items.append({"doc_id": str(doc_id), "text": "" if doc_txt is None else str(doc_txt)})
    else:
        for cand in candidates:
            doc_id = str(cand["doc_id"])
            raw_txt = cand.get("text")
            if raw_txt is None and text_lookup is not None:
                raw_txt = text_lookup.get(doc_id, "")
            entry = {k: v for k, v in cand.items() if k != "text"}
            entry["doc_id"] = doc_id
            entry["text"] = "" if raw_txt is None else str(raw_txt)
            items.append(entry)

    valid_items = [
        it for it in items if _is_informative_text(_clean_for_similarity(it["text"]))
    ]
    if not valid_items:
        return []

    sims = calculate_batch_semantic_similarity(
        [query_text] * len(valid_items),
        [it["text"] for it in valid_items],
        model_name=model_name,
        device=device,
        use_cache=use_cache,
        max_chunk_words=max_chunk_words,
        chunk_overlap_words=chunk_overlap_words,
        long_text_strategy=long_text_strategy,
    )

    ranked: list[dict[str, Any]] = []
    for it, sem_sim in zip(valid_items, sims):
        out_item = {k: v for k, v in it.items() if k != "text"}
        out_item["semantic_similarity"] = round(float(sem_sim), 6)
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
    use_cache: bool = True,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    long_text_strategy: str = "auto",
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
        use_cache=use_cache,
        max_chunk_words=max_chunk_words,
        chunk_overlap_words=chunk_overlap_words,
        long_text_strategy=long_text_strategy,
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
