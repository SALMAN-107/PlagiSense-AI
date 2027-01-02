"""Evaluation helpers for human-readable analysis result summaries."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_SUSPICIOUS_CATEGORIES = {
    "exact match",
    "near-duplicate match",
    "potential paraphrase",
    "model-flagged similarity",
}


def summarize_analysis(
    sentences: Sequence[Mapping[str, Any]],
    essay_text: str,
) -> dict[str, Any]:
    """Summarize detections and calculate suspicious-text coverage, not a plagiarism rate."""
    total_words = len(_WORD_RE.findall(essay_text))
    suspicious = [
        item for item in sentences if item.get("category") in _SUSPICIOUS_CATEGORIES
    ]
    # A repeated result row for the same submitted sentence must not inflate
    # document-level coverage. Keep category counts unchanged for diagnostics.
    unique_suspicious_texts = {
        str(item.get("submitted_sentence", "")).strip()
        for item in suspicious
        if str(item.get("submitted_sentence", "")).strip()
    }
    suspicious_words = sum(
        len(_WORD_RE.findall(sentence)) for sentence in unique_suspicious_texts
    )
    # Defensive bound: coverage is a proportion of the submitted essay and
    # must never exceed 100%, even if upstream results overlap.
    suspicious_words = min(suspicious_words, total_words)
    exact_count = sum(item.get("category") == "exact match" for item in suspicious)
    near_count = sum(
        item.get("category") == "near-duplicate match" for item in suspicious
    )
    paraphrase_count = sum(
        item.get("category") == "potential paraphrase" for item in suspicious
    )
    model_flagged_count = sum(
        item.get("category") == "model-flagged similarity" for item in suspicious
    )
    coverage = (suspicious_words / total_words * 100.0) if total_words else 0.0
    return {
        "total_sentences": len(sentences),
        "total_words": total_words,
        "suspicious_count": len(suspicious),
        "exact_match_count": exact_count,
        "near_duplicate_count": near_count,
        "potential_paraphrase_count": paraphrase_count,
        "model_flagged_count": model_flagged_count,
        "suspicious_word_count": suspicious_words,
        "overall_similarity_indicator": round(coverage, 2),
        "scoring_method": (
            "Suspicious-text coverage = words in sentences flagged as exact, near-duplicate, "
            "or potential paraphrase divided by all essay words. This is a similarity "
            "indicator, not a plagiarism percentage or a definitive finding."
        ),
    }
