"""Exact and long-span matching helpers for suspicious passages."""

from __future__ import annotations

import re
from typing import Any

from src.preprocessing import preprocess_text

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def find_exact_match(
    submitted_text: str,
    reference_text: str,
    *,
    min_substring_words: int = 8,
) -> dict[str, Any]:
    """Find a whole-text equality or the longest shared contiguous word sequence."""
    submitted_words = _WORD_RE.findall(submitted_text)
    reference_words = _WORD_RE.findall(reference_text)
    normalized_submitted = preprocess_text(submitted_text)
    normalized_reference = preprocess_text(reference_text)

    if normalized_submitted and normalized_submitted == normalized_reference:
        return {
            "is_exact_match": True,
            "matched_passage": reference_text.strip(),
            "matched_word_count": len(reference_words),
        }
    if min_substring_words < 1:
        raise ValueError("min_substring_words must be at least 1.")

    previous = [0] * (len(reference_words) + 1)
    best_length = 0
    best_end = 0
    for submitted_word in submitted_words:
        current = [0] * (len(reference_words) + 1)
        for index, reference_word in enumerate(reference_words, start=1):
            if submitted_word.casefold() == reference_word.casefold():
                current[index] = previous[index - 1] + 1
                if current[index] > best_length:
                    best_length = current[index]
                    best_end = index
        previous = current

    start = best_end - best_length
    passage = " ".join(reference_words[start:best_end])
    is_match = best_length >= min_substring_words
    return {
        "is_exact_match": is_match,
        "matched_passage": passage if is_match else "",
        "matched_word_count": best_length if is_match else 0,
    }
