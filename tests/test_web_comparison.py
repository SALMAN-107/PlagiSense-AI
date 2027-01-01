"""Offline tests for public-page extraction and passage comparison."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from src.source_fetcher import SourceFetchError, _TextExtractor, _validate_public_url
from src.web_comparison import compare_with_source


class TestPageTextExtraction(unittest.TestCase):
    def test_html_extractor_ignores_script_and_navigation(self):
        parser = _TextExtractor()
        parser.feed("<html><nav>Menu</nav><article><p>Useful paragraph text.</p>"
                    "<script>bad()</script></article></html>")
        output = " ".join(" ".join(parser.parts).split())
        self.assertIn("Useful paragraph text.", output)
        self.assertNotIn("Menu", output)
        self.assertNotIn("bad()", output)

    @patch("src.source_fetcher.socket.getaddrinfo")
    def test_private_address_is_rejected(self, mock_dns):
        mock_dns.return_value = [(2, 1, 6, "", ("127.0.0.1", 80))]
        with self.assertRaisesRegex(SourceFetchError, "Private"):
            _validate_public_url("http://example.test/page")

    def test_non_http_url_is_rejected(self):
        with self.assertRaisesRegex(SourceFetchError, "HTTP/HTTPS"):
            _validate_public_url("file:///etc/passwd")


class TestPassageComparison(unittest.TestCase):
    def test_exact_passage_is_reported_with_source_attribution(self):
        sentence = (
            "Machine learning algorithms identify complex patterns in large datasets."
        )
        result = compare_with_source(sentence, {
            "title": "Example research page", "url": "https://example.org/paper",
            "text": sentence + " Another unrelated sentence about ocean currents.",
        })
        self.assertEqual(result["comparison_status"], "completed")
        self.assertEqual(len(result["matches"]), 1)
        candidate = result["matches"][0]["best_candidates"][0]
        self.assertEqual(candidate["exact_match_indicator"], 1.0)
        self.assertEqual(result["source"]["url"], "https://example.org/paper")

    def test_empty_source_text_returns_no_comparable_text(self):
        result = compare_with_source("A sentence with enough words to compare.", {"url": "https://example.org"})
        self.assertEqual(result["comparison_status"], "no_comparable_text")


if __name__ == "__main__":
    unittest.main()
