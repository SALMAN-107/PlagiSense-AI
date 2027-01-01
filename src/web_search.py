"""General web search adapter using the Brave Search API."""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.academic_search import SearchProviderError

_TIMEOUT_SECONDS = 15


def search_web(query: str, *, count: int = 5, api_key: str | None = None) -> list[dict[str, Any]]:
    """Search public web pages with Brave; requires BRAVE_SEARCH_API_KEY."""
    if not query.strip():
        return []
    key = api_key or os.getenv("BRAVE_SEARCH_API_KEY")
    if not key:
        raise SearchProviderError(
            "General web search is not configured. Set BRAVE_SEARCH_API_KEY in your .env file."
        )
    params = urlencode({"q": query.strip(), "count": max(1, min(count, 20))})
    request = Request(
        "https://api.search.brave.com/res/v1/web/search?" + params,
        headers={"Accept": "application/json", "X-Subscription-Token": key,
                 "User-Agent": "PlagiSenseAI/2.0"},
    )
    try:
        with urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            payload = response.read(4 * 1024 * 1024 + 1)
        if len(payload) > 4 * 1024 * 1024:
            raise SearchProviderError("Web search response exceeded 4 MB.")
        data = json.loads(payload.decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SearchProviderError(f"General web search failed: {exc}") from exc

    results = []
    for item in (data.get("web") or {}).get("results", []):
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        if not title or not url:
            continue
        results.append({
            "provider": "Brave Search",
            "source_type": "web",
            "title": title,
            "url": url,
            "authors": [],
            "publication_year": None,
            "doi": "",
            "abstract": str(item.get("description") or ""),
            "retrieval_status": "snippet_only",
        })
    return results
