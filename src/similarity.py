"""Traditional similarity calculations and reusable lexical retrieval indices."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.semantic_detection import (
    _clean_for_similarity,
    compute_tfidf_cosine_batch,
    compute_word_ngram_similarity,
)

_WORD_RE = re.compile(r"\w+")


def _tokenize_for_ngrams(
    text: Any,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> list[str]:
    """Normalize and tokenize text into word tokens for lexical indexing."""
    cleaned = _clean_for_similarity(text)
    if not cleaned:
        return []
    if lowercase:
        cleaned = cleaned.lower()
    if strip_punctuation:
        return _WORD_RE.findall(cleaned)
    return cleaned.split()


def compute_jaccard_from_sets(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between precomputed sets without allocating a union."""
    if not set_a or not set_b:
        return 0.0
    if len(set_a) > len(set_b):
        set_a, set_b = set_b, set_a
    inter = sum(1 for item in set_a if item in set_b)
    if inter == 0:
        return 0.0
    union = len(set_a) + len(set_b) - inter
    return float(inter / union) if union > 0 else 0.0


def compute_unigram_set(
    text: Any,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> set[str]:
    """Return the set of normalized unigram tokens for a passage."""
    return set(
        _tokenize_for_ngrams(
            text, lowercase=lowercase, strip_punctuation=strip_punctuation
        )
    )


def compute_word_ngram_set(
    text: Any,
    n: int = 2,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> set[str]:
    """Return the set of normalized word n-grams for a passage."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    words = _tokenize_for_ngrams(
        text, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass
class WordNgramIndex:
    """Reusable inverted index and cached sets for fast word n-gram retrieval."""

    passage_ids: tuple[str, ...]
    ngram_sets: dict[str, set[str]]
    unigram_sets: dict[str, set[str]]
    inverted_index: dict[str, list[str]] = field(default_factory=dict)
    unigram_inverted_index: dict[str, list[str]] = field(default_factory=dict)
    n: int = 2
    lowercase: bool = True
    strip_punctuation: bool = True
    max_posting_fraction: float = 0.7
    min_posting_cap_corpus_size: int = 200
    build_time_sec: float = 0.0

    def __len__(self) -> int:
        return len(self.passage_ids)

    def _query_representations(
        self, text: Any
    ) -> tuple[list[str], set[str], set[str]]:
        words = _tokenize_for_ngrams(
            text, lowercase=self.lowercase, strip_punctuation=self.strip_punctuation
        )
        if not words:
            return [], set(), set()
        unigrams = set(words)
        if len(words) < self.n:
            return words, set(), unigrams
        ngrams = {" ".join(words[i : i + self.n]) for i in range(len(words) - self.n + 1)}
        return words, ngrams, unigrams

    def score_doc(
        self,
        doc_id: str,
        query_ngrams: set[str],
        query_unigrams: set[str],
    ) -> float:
        """Compute word n-gram Jaccard using cached sets (unigram fallback for short text)."""
        doc_ngrams = self.ngram_sets.get(doc_id)
        doc_unigrams = self.unigram_sets.get(doc_id)
        if not doc_unigrams or not query_unigrams:
            return 0.0
        if not query_ngrams or not doc_ngrams:
            return compute_jaccard_from_sets(query_unigrams, doc_unigrams)
        return compute_jaccard_from_sets(query_ngrams, doc_ngrams)

    def score_docs(
        self,
        text: Any,
        doc_ids: Sequence[str],
        *,
        query_ngrams: set[str] | None = None,
        query_unigrams: set[str] | None = None,
    ) -> dict[str, float]:
        """Score a specific subset of candidate doc IDs against query text."""
        if query_ngrams is None or query_unigrams is None:
            _, query_ngrams, query_unigrams = self._query_representations(text)
        if not query_unigrams:
            return {str(doc_id): 0.0 for doc_id in doc_ids}
        return {
            str(doc_id): self.score_doc(str(doc_id), query_ngrams, query_unigrams)
            for doc_id in doc_ids
        }

    def _gather_postings(
        self,
        terms: set[str],
        index_map: dict[str, list[str]],
    ) -> set[str]:
        candidates: set[str] = set()
        n_docs = len(self.passage_ids)
        use_cap = n_docs >= self.min_posting_cap_corpus_size
        cap = max(int(n_docs * self.max_posting_fraction), 20) if use_cap else n_docs + 1
        for term in terms:
            posting = index_map.get(term)
            if not posting:
                continue
            if use_cap and len(posting) > cap:
                continue
            candidates.update(posting)
        return candidates

    def query(
        self,
        text: Any,
        *,
        top_k: int = 40,
        min_similarity: float = 0.0,
        use_unigram_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k passages sharing word n-grams via inverted posting lists."""
        words, query_ngrams, query_unigrams = self._query_representations(text)
        if not words or top_k <= 0:
            return []

        if query_ngrams:
            candidate_ids = self._gather_postings(query_ngrams, self.inverted_index)
            if not candidate_ids and use_unigram_fallback:
                candidate_ids = self._gather_postings(
                    query_unigrams, self.unigram_inverted_index
                )
        elif use_unigram_fallback:
            candidate_ids = self._gather_postings(
                query_unigrams, self.unigram_inverted_index
            )
        else:
            return []

        if not candidate_ids:
            return []

        scored: list[dict[str, Any]] = []
        for doc_id in candidate_ids:
            score = self.score_doc(doc_id, query_ngrams, query_unigrams)
            if score >= min_similarity and score > 0.0:
                scored.append(
                    {
                        "doc_id": doc_id,
                        "word_ngram_similarity": round(score, 6),
                    }
                )
        scored.sort(key=lambda item: (-item["word_ngram_similarity"], item["doc_id"]))
        return scored[:top_k]


def build_word_ngram_index(
    passages: Mapping[str, str],
    *,
    n: int = 2,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    max_posting_fraction: float = 0.7,
) -> WordNgramIndex:
    """Build a cached inverted index over word n-grams (and unigrams for short queries)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    t0 = time.perf_counter()
    passage_ids = tuple(str(pid) for pid in passages)
    ngram_sets: dict[str, set[str]] = {}
    unigram_sets: dict[str, set[str]] = {}
    inv: dict[str, list[str]] = defaultdict(list)
    uni_inv: dict[str, list[str]] = defaultdict(list)

    for pid in passage_ids:
        words = _tokenize_for_ngrams(
            passages[pid], lowercase=lowercase, strip_punctuation=strip_punctuation
        )
        unigrams = set(words)
        unigram_sets[pid] = unigrams
        for tok in unigrams:
            uni_inv[tok].append(pid)
        if len(words) >= n:
            ngrams = {
                " ".join(words[i : i + n]) for i in range(len(words) - n + 1)
            }
        else:
            ngrams = set()
        ngram_sets[pid] = ngrams
        for gram in ngrams:
            inv[gram].append(pid)

    return WordNgramIndex(
        passage_ids=passage_ids,
        ngram_sets=ngram_sets,
        unigram_sets=unigram_sets,
        inverted_index=dict(inv),
        unigram_inverted_index=dict(uni_inv),
        n=n,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        max_posting_fraction=max_posting_fraction,
        build_time_sec=time.perf_counter() - t0,
    )


@dataclass
class TfidfRetrievalIndex:
    """Reusable fitted TF-IDF vectorizer and L2-normalized sparse corpus matrix."""

    passage_ids: tuple[str, ...]
    doc_id_to_row: dict[str, int]
    vectorizer: TfidfVectorizer | None
    matrix: Any  # scipy.sparse.csr_matrix | None
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 25000
    build_time_sec: float = 0.0

    def __len__(self) -> int:
        return len(self.passage_ids)

    def _transform_query(self, text: Any) -> Any:
        if self.vectorizer is None or self.matrix is None:
            return None
        cleaned = _clean_for_similarity(text)
        if not cleaned:
            return None
        q_vec = self.vectorizer.transform([cleaned])
        if q_vec.nnz == 0:
            return None
        return q_vec

    def score_docs(self, text: Any, doc_ids: Sequence[str]) -> dict[str, float]:
        """Compute TF-IDF cosine scores only for the requested candidate IDs."""
        if not doc_ids:
            return {}
        q_vec = self._transform_query(text)
        if q_vec is None:
            return {str(doc_id): 0.0 for doc_id in doc_ids}
        valid_ids: list[str] = []
        row_indices: list[int] = []
        for doc_id in doc_ids:
            key = str(doc_id)
            row_idx = self.doc_id_to_row.get(key)
            if row_idx is not None:
                valid_ids.append(key)
                row_indices.append(row_idx)
        scores: dict[str, float] = {str(doc_id): 0.0 for doc_id in doc_ids}
        if not row_indices:
            return scores
        sub_scores = (q_vec @ self.matrix[row_indices].T).toarray().ravel()
        for key, val in zip(valid_ids, sub_scores):
            scores[key] = float(np.clip(val, 0.0, 1.0))
        return scores

    def query(
        self,
        text: Any,
        *,
        top_k: int = 40,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k passages via sparse dot product (non-zero postings only)."""
        if top_k <= 0:
            return []
        q_vec = self._transform_query(text)
        if q_vec is None:
            return []
        # Sparse row x matrix.T yields only passages sharing at least one TF-IDF feature
        row_scores = (q_vec @ self.matrix.T).tocsr()
        if row_scores.nnz == 0:
            return []
        indices = row_scores.indices
        data = row_scores.data
        scored: list[dict[str, Any]] = []
        for idx, val in zip(indices, data):
            score = float(np.clip(val, 0.0, 1.0))
            if score >= min_similarity and score > 0.0:
                scored.append(
                    {
                        "doc_id": self.passage_ids[int(idx)],
                        "tfidf_cosine_similarity": round(score, 6),
                    }
                )
        scored.sort(key=lambda item: (-item["tfidf_cosine_similarity"], item["doc_id"]))
        return scored[:top_k]


def build_tfidf_index(
    passages: Mapping[str, str],
    *,
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 25000,
    max_df: float = 0.85,
) -> TfidfRetrievalIndex:
    """Fit a TF-IDF retrieval index once over reference passages for fast reuse."""
    t0 = time.perf_counter()
    passage_ids = tuple(str(pid) for pid in passages)
    doc_id_to_row = {pid: idx for idx, pid in enumerate(passage_ids)}
    texts = [_clean_for_similarity(passages[pid]) for pid in passage_ids]
    non_empty = [txt for txt in texts if txt]
    if not non_empty:
        return TfidfRetrievalIndex(
            passage_ids=passage_ids,
            doc_id_to_row=doc_id_to_row,
            vectorizer=None,
            matrix=None,
            ngram_range=ngram_range,
            max_features=max_features,
            build_time_sec=time.perf_counter() - t0,
        )

    effective_max_df: float | int = max_df if len(non_empty) >= 10 else 1.0
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        max_df=effective_max_df,
        token_pattern=r"(?u)\b\w+\b",
    )
    try:
        matrix = vectorizer.fit_transform(texts).tocsr()
    except ValueError:
        # Fallback if max_df pruned every token (e.g., identical passages)
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        try:
            matrix = vectorizer.fit_transform(texts).tocsr()
        except ValueError:
            return TfidfRetrievalIndex(
                passage_ids=passage_ids,
                doc_id_to_row=doc_id_to_row,
                vectorizer=None,
                matrix=None,
                ngram_range=ngram_range,
                max_features=max_features,
                build_time_sec=time.perf_counter() - t0,
            )

    return TfidfRetrievalIndex(
        passage_ids=passage_ids,
        doc_id_to_row=doc_id_to_row,
        vectorizer=vectorizer,
        matrix=matrix,
        ngram_range=ngram_range,
        max_features=max_features,
        build_time_sec=time.perf_counter() - t0,
    )


def calculate_similarity_features(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    *,
    vectorizer: TfidfVectorizer | None = None,
) -> list[dict[str, Any]]:
    """Calculate aligned word n-gram and TF-IDF cosine similarity measurements."""
    if len(texts_a) != len(texts_b):
        raise ValueError("texts_a and texts_b must have equal length.")
    tfidf_scores = compute_tfidf_cosine_batch(texts_a, texts_b, vectorizer=vectorizer)
    return [
        {
            "word_ngram_similarity": float(compute_word_ngram_similarity(a, b)),
            "tfidf_cosine_similarity": float(tfidf_scores[index]),
        }
        for index, (a, b) in enumerate(zip(texts_a, texts_b))
    ]


def calculate_similarity_dataframe(
    pairs: Sequence[tuple[str, str]],
    *,
    vectorizer: TfidfVectorizer | None = None,
) -> pd.DataFrame:
    """Return similarity measurements as a DataFrame for downstream consumers."""
    return pd.DataFrame(
        calculate_similarity_features(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            vectorizer=vectorizer,
        )
    )
