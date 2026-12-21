"""Text normalization and sentence segmentation used by the analysis pipeline."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY_RE = re.compile(
    r'(?<=[.!?])(?:["\')\]]*)\s+(?=["\'(\[]?[A-Z0-9])'
)
_LINE_BOUNDARY_RE = re.compile(r"(?:\r?\n)+")
_COMMON_ABBREVIATIONS = {
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "sr",
    "jr",
    "vs",
    "e.g",
    "i.e",
}


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace without removing source words."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\x00", " ")
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def split_sentences(text: str) -> list[str]:
    """Split text at sentence-ending punctuation while retaining sentence text."""
    if not text or not text.strip():
        return []
    normalized = unicodedata.normalize("NFKC", str(text)).replace("\x00", " ")
    paragraphs = [
        part.strip()
        for part in _LINE_BOUNDARY_RE.split(normalized)
        if part.strip()
    ]
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(
            part.strip()
            for part in _SENTENCE_BOUNDARY_RE.split(paragraph)
            if part.strip()
        )
    merged: list[str] = []
    for sentence in sentences:
        if merged:
            previous_last_word = re.findall(r"[A-Za-z.]+$", merged[-1])
            abbreviation = (
                previous_last_word[-1].rstrip(".").casefold()
                if previous_last_word
                else ""
            )
            if abbreviation in _COMMON_ABBREVIATIONS:
                merged[-1] = f"{merged[-1]} {sentence}"
                continue
        merged.append(sentence)
    return merged


def preprocess_text(text: str) -> str:
    """Return a lowercase, whitespace-normalized form for lexical comparisons."""
    return clean_text(text).casefold()
