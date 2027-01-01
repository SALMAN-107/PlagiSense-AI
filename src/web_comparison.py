"""Passage-level comparison of essay sentences with retrieved public source text."""
from __future__ import annotations

from typing import Any

from src.preprocessing import split_sentences
from src.semantic_detection import (
    calculate_batch_semantic_similarity,
    compute_char_ngram_similarity,
    compute_exact_match_indicator,
    compute_word_ngram_similarity,
)


def compare_with_source(
    essay_text: str, source: dict[str, Any], *, top_k: int = 3,
    include_semantic: bool = False,
) -> dict[str, Any]:
    """Compare essay sentences against one retrieved source page.

    Semantic comparison is opt-in because it may download/load Sentence-BERT weights.
    Scores are similarity indicators, not a plagiarism verdict.
    """
    essay_sentences = split_sentences(essay_text)
    source_sentences = split_sentences(str(source.get("text") or ""))
    source_sentences = [s for s in source_sentences if len(s.split()) >= 5]
    matches: list[dict[str, Any]] = []
    if not essay_sentences or not source_sentences:
        return {"source": {k: v for k, v in source.items() if k != "text"},
                "matches": [], "comparison_status": "no_comparable_text"}

    for essay_index, essay_sentence in enumerate(essay_sentences):
        scored = []
        for source_index, source_sentence in enumerate(source_sentences):
            word = compute_word_ngram_similarity(essay_sentence, source_sentence)
            char = compute_char_ngram_similarity(essay_sentence, source_sentence)
            exact = compute_exact_match_indicator(essay_sentence, source_sentence)
            semantic = None
            if include_semantic:
                semantic = float(calculate_batch_semantic_similarity(
                    [essay_sentence], [source_sentence]
                )[0])
            scored.append({
                "source_sentence_index": source_index,
                "source_passage": source_sentence,
                "word_ngram_similarity": round(float(word), 4),
                "char_ngram_similarity": round(float(char), 4),
                "exact_match_indicator": round(float(exact), 4),
                "semantic_similarity": round(float(semantic), 4) if semantic is not None else None,
            })
        scored.sort(
            key=lambda item: (
                item["exact_match_indicator"],
                item["semantic_similarity"] if item["semantic_similarity"] is not None
                else max(item["word_ngram_similarity"], item["char_ngram_similarity"]),
                item["word_ngram_similarity"],
            ), reverse=True
        )
        best = scored[:max(1, min(top_k, 5))]
        if best and (
            best[0]["exact_match_indicator"] > 0
            or best[0]["word_ngram_similarity"] >= 0.15
            or best[0]["char_ngram_similarity"] >= 0.20
            or (best[0]["semantic_similarity"] is not None and best[0]["semantic_similarity"] >= 0.60)
        ):
            matches.append({
                "essay_sentence_index": essay_index,
                "essay_sentence": essay_sentence,
                "best_candidates": best,
            })
    return {
        "source": {k: v for k, v in source.items() if k != "text"},
        "matches": matches,
        "compared_essay_sentences": len(essay_sentences),
        "source_sentence_count": len(source_sentences),
        "comparison_status": "completed",
        "notice": "Similarity candidates require human review; they do not establish plagiarism.",
    }
