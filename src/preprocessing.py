"""Text normalization and sentence segmentation used by the analysis pipeline."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\\s+")
_LINE_BOUNDARY_RE = re.compile(r"(?:\\r?\\n)+")
_SENTENCE_END_RE = re.compile(r"""([.!?]+["')\\]]*)(\\s+)""")
_COMMON_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "vs", "e.g", "i.e",
    "u.s", "u.k", "etc", "no", "fig", "inc", "ltd", "dept", "approx",
}


def clean_text(text: str) -> str:
    """Normalize Unicode and collapse whitespace for comparison features."""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.replace("\\x00", " ")
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _split_paragraph(paragraph: str) -> list[str]:
    """Split one paragraph, avoiding common abbreviations and decimal numbers."""
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(paragraph):
        punctuation = match.group(1)
        boundary_end = match.end(1)
        prefix = paragraph[start:match.start(1)].rstrip()
        token_match = re.search(r"([A-Za-z]+(?:\\.[A-Za-z]+)*)$", prefix)
        last_token = token_match.group(1).casefold() if token_match else ""
        is_decimal = (
            punctuation.startswith(".")
            and match.start(1) > 0
            and boundary_end < len(paragraph)
            and paragraph[match.start(1) - 1].isdigit()
            and paragraph[boundary_end:boundary_end + 1].isdigit()
        )
        is_initial = bool(re.fullmatch(r"[a-z]", last_token))
        if punctuation.startswith(".") and (
            last_token in _COMMON_ABBREVIATIONS or is_decimal or is_initial
        ):
            continue
        segment = paragraph[start:boundary_end].strip()
        if segment:
            parts.append(segment)
        start = match.end()
    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_sentences(text: str) -> list[str]:
    """Split text while preserving paragraph boundaries and sentence punctuation.

    Unlike clean_text(), this function deliberately does not collapse newlines
    before segmentation. It also recognizes sentence endings before lowercase
    words and avoids common abbreviation/decimal false positives.
    """
    if not text or not str(text).strip():
        return []
    normalized = unicodedata.normalize("NFKC", str(text)).replace("\\x00", " ")
    paragraphs = [
        part.strip()
        for part in _LINE_BOUNDARY_RE.split(normalized)
        if part.strip()
    ]
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(_split_paragraph(paragraph))
    return sentences


def preprocess_text(text: str) -> str:
    """Return a lowercase, whitespace-normalized form for lexical comparisons."""
    return clean_text(text).casefold()
