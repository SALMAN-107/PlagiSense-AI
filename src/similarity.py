"""Traditional similarity calculations backed by the semantic feature module."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.semantic_detection import (
    compute_tfidf_cosine_batch,
    compute_word_ngram_similarity,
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
