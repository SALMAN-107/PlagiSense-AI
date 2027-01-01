"""Academic metadata search adapters for OpenAlex, Semantic Scholar, and Crossref.

These adapters discover candidate sources; they do not claim that a paper's full text
was inspected. Full-text comparison is a separate, permission-aware stage.
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

_TIMEOUT_SECONDS = 15
_USER_AGENT = "PlagiSenseAI/2.0 (academic similarity screening)"


class SearchProviderError(RuntimeError):
    """Raised when a search provider cannot return a usable response."""


def _get_json(url: str, *, headers: dict[str, str] | None = None) -> dict[str, Any]:
    request_headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    request_headers.update(headers or {})
    request = Request(url, headers=request_headers)
    try:
        with urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            payload = response.read(4 * 1024 * 1024 + 1)
        if len(payload) > 4 * 1024 * 1024:
            raise SearchProviderError("Search provider response exceeded 4 MB.")
        data = json.loads(payload.decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SearchProviderError(f"Academic search request failed: {exc}") from exc
    if not isinstance(data, dict):
        raise SearchProviderError("Academic search provider returned an invalid response.")
    return data


def _normalize_source(
    *, provider: str, title: str, url: str | None, authors: list[str] | None = None,
    year: int | None = None, doi: str | None = None, abstract: str | None = None,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "source_type": "academic",
        "title": title.strip(),
        "url": url or "",
        "authors": authors or [],
        "publication_year": year,
        "doi": doi or "",
        "abstract": abstract or "",
        "retrieval_status": "metadata_only",
    }


def search_openalex(query: str, *, per_page: int = 5, mailto: str | None = None) -> list[dict[str, Any]]:
    """Search OpenAlex works by title/abstract/full-text indexed terms."""
    if not query.strip():
        return []
    params = {"search": query.strip(), "per-page": max(1, min(per_page, 25)),
              "select": "id,doi,title,publication_year,authorships,primary_location,biblio"}
    email = mailto or os.getenv("OPENALEX_EMAIL")
    if email:
        params["mailto"] = email
    data = _get_json("https://api.openalex.org/works?" + urlencode(params))
    results = []
    for item in data.get("results", []):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        authors = [
            str((entry.get("author") or {}).get("display_name") or "")
            for entry in item.get("authorships", [])[:8]
        ]
        location = item.get("primary_location") or {}
        landing = location.get("landing_page_url") or item.get("doi") or item.get("id")
        results.append(_normalize_source(
            provider="OpenAlex", title=title, url=str(landing or ""),
            authors=[a for a in authors if a],
            year=item.get("publication_year"), doi=str(item.get("doi") or ""),
        ))
    return results


def search_semantic_scholar(
    query: str, *, per_page: int = 5, api_key: str | None = None
) -> list[dict[str, Any]]:
    """Search Semantic Scholar. API key is optional but recommended for higher limits."""
    if not query.strip():
        return []
    params = urlencode({"query": query.strip(), "limit": max(1, min(per_page, 20)),
                        "fields": "title,year,authors,url,externalIds,abstract"})
    headers = {"x-api-key": api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")} if (
        api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    ) else None
    data = _get_json("https://api.semanticscholar.org/graph/v1/paper/search?" + params,
                     headers=headers)
    results = []
    for item in data.get("data", []):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        ids = item.get("externalIds") or {}
        results.append(_normalize_source(
            provider="Semantic Scholar", title=title, url=str(item.get("url") or ""),
            authors=[str(a.get("name")) for a in item.get("authors", [])[:8] if a.get("name")],
            year=item.get("year"), doi=str(ids.get("DOI") or ""),
            abstract=str(item.get("abstract") or ""),
        ))
    return results


def search_crossref(query: str, *, per_page: int = 5) -> list[dict[str, Any]]:
    """Search Crossref works metadata."""
    if not query.strip():
        return []
    params = urlencode({"query.bibliographic": query.strip(),
                        "rows": max(1, min(per_page, 20)),
                        "select": "title,author,published,DOI,URL"})
    data = _get_json("https://api.crossref.org/works?" + params)
    results = []
    for item in (data.get("message") or {}).get("items", []):
        titles = item.get("title") or []
        title = str(titles[0] if titles else "").strip()
        if not title:
            continue
        date_parts = ((item.get("published") or {}).get("date-parts") or [[None]])[0]
        year = date_parts[0] if date_parts else None
        authors = [
            " ".join(filter(None, [a.get("given"), a.get("family")]))
            for a in item.get("author", [])[:8]
        ]
        results.append(_normalize_source(
            provider="Crossref", title=title, url=str(item.get("URL") or ""),
            authors=[a for a in authors if a], year=year, doi=str(item.get("DOI") or ""),
        ))
    return results


def search_academic_sources(
    query: str, *, providers: tuple[str, ...] = ("openalex", "semantic_scholar"),
    per_provider: int = 5,
) -> list[dict[str, Any]]:
    """Run selected academic providers independently; preserve partial successes."""
    adapters = {
        "openalex": search_openalex,
        "semantic_scholar": search_semantic_scholar,
        "crossref": search_crossref,
    }
    found: list[dict[str, Any]] = []
    errors: list[str] = []
    for provider in providers:
        adapter = adapters.get(provider)
        if adapter is None:
            errors.append(f"Unsupported academic provider: {provider}")
            continue
        try:
            found.extend(adapter(query, per_page=per_provider))
        except SearchProviderError as exc:
            errors.append(f"{provider}: {exc}")
    unique: dict[str, dict[str, Any]] = {}
    for source in found:
        key = (source.get("doi") or source.get("url") or source.get("title", "")).casefold()
        if key:
            unique.setdefault(key, source)
    results = list(unique.values())
    for item in results:
        item["provider_errors"] = errors
    return results
