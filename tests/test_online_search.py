"""Offline tests for online source query planning and provider adapters."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from src.online_search import build_search_queries, search_online_sources
from src.academic_search import SearchProviderError, search_openalex
from src.web_search import search_web


class TestQueryPlanning(unittest.TestCase):
    def test_selects_unique_informative_sentences(self):
        text = (
            "Short line. "
            "Artificial intelligence systems are increasingly used to improve medical diagnosis. "
            "Artificial intelligence systems are increasingly used to improve medical diagnosis. "
            "Machine learning models can identify complex patterns in large clinical datasets."
        )
        queries = build_search_queries(text, max_queries=5)
        self.assertEqual(len(queries), 2)
        self.assertTrue(all(len(query) <= 280 for query in queries))

    def test_empty_text_returns_no_queries(self):
        self.assertEqual(build_search_queries("Tiny text."), [])


class TestProviderAdapters(unittest.TestCase):
    @patch("src.academic_search._get_json")
    def test_openalex_normalizes_metadata(self, mock_get):
        mock_get.return_value = {"results": [{
            "title": "AI in Medicine", "publication_year": 2024,
            "doi": "https://doi.org/10.1234/example",
            "authorships": [{"author": {"display_name": "A. Researcher"}}],
            "primary_location": {"landing_page_url": "https://example.org/paper"},
        }]}
        result = search_openalex("AI in medicine")
        self.assertEqual(result[0]["provider"], "OpenAlex")
        self.assertEqual(result[0]["title"], "AI in Medicine")
        self.assertEqual(result[0]["publication_year"], 2024)

    @patch("src.web_search.urlopen")
    def test_brave_requires_key(self, mock_urlopen):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(SearchProviderError, "BRAVE_SEARCH_API_KEY"):
                search_web("machine learning plagiarism")
        mock_urlopen.assert_not_called()

    @patch("src.online_search.search_web")
    @patch("src.online_search.search_academic_sources")
    def test_unified_search_deduplicates_urls(self, academic, web):
        academic.return_value = [{
            "provider": "OpenAlex", "source_type": "academic", "title": "Paper",
            "url": "https://example.org/paper", "authors": [], "publication_year": 2024,
            "doi": "", "abstract": "", "retrieval_status": "metadata_only",
        }]
        web.return_value = [{
            "provider": "Brave Search", "source_type": "web", "title": "Paper copy",
            "url": "https://example.org/paper/", "authors": [], "publication_year": None,
            "doi": "", "abstract": "", "retrieval_status": "snippet_only",
        }]
        result = search_online_sources("Artificial intelligence improves medical diagnosis.")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(len(result["queries"]), 1)


if __name__ == "__main__":
    unittest.main()
