"""Query planning and unified online source discovery for PlagiSense AI."""
from __future__ import annotations

import re
from typing import Any, Iterable

from src.academic_search import search_academic_sources
from src.web_search import search_web

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")


def build_search_queries(text: str, *, max_queries: int = 8, min_words: int = 7) -> list[str]:
    """Select distinctive, sufficiently informative sentences as search queries.

    Only selected sentence excerpts are sent to providers, never the complete essay.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = " ".join(raw.split()).strip(" \t\r\n-•")
        words = _WORD_RE.findall(sentence)
        normalized = sentence.casefold()
        if len(words) < min_words or len(sentence) < 45 or normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(sentence[:280])
    # Prefer longer, more distinctive queries, while retaining document order on ties.
    ranked = sorted(enumerate(candidates), key=lambda pair: (-len(_WORD_RE.findall(pair[1])), pair[0]))
    chosen = [sentence for _, sentence in ranked[:max(1, min(max_queries, 20))]]
    return chosen


def search_online_sources(
    text: str, *, include_academic: bool = True, include_web: bool = True,
    include_crossref: bool = False, max_queries: int = 6, per_provider: int = 5,
) -> dict[str, Any]:
    """Search selected academic and general-web providers and deduplicate sources."""
    queries = build_search_queries(text, max_queries=max_queries)
    if not queries:
        return {"queries": [], "sources": [], "errors": ["No sufficiently informative sentences found."]}
    sources: list[dict[str, Any]] = []
    errors: list[str] = []
    for query in queries:
        if include_academic:
            providers = ("openalex", "semantic_scholar") + (("crossref",) if include_crossref else ())
            try:
                sources.extend(search_academic_sources(
                    query, providers=providers, per_provider=per_provider
                ))
            except Exception as exc:  # provider isolation: retain other query results
                errors.append(f"Academic search: {exc}")
        if include_web:
            try:
                sources.extend(search_web(query, count=per_provider))
            except Exception as exc:  # provider isolation: retain academic results
                errors.append(f"Web search: {exc}")
    unique: dict[str, dict[str, Any]] = {}
    for source in sources:
        url = str(source.get("url") or "").strip().rstrip("/")
        key = url.casefold() or str(source.get("title") or "").casefold()
        if key:
            unique.setdefault(key, source)
    return {"queries": queries, "sources": list(unique.values()), "errors": errors}
