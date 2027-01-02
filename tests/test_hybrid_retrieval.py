"""Regression tests for hybrid candidate retrieval (MinHash/LSH + lexical + semantic)."""

from __future__ import annotations

import unittest
from typing import Sequence
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.integration import (
    HybridRetrievalConfig,
    HybridRetrievalIndex,
    _candidate_ids_legacy,
    analyze_essay,
    build_hybrid_retrieval_index,
    clear_retrieval_cache,
    retrieve_hybrid_candidates,
)
from src.minhash_lsh import build_lsh_index, retrieve_candidates
from src.semantic_detection import FEATURE_COLUMNS
from src.similarity import (
    build_tfidf_index,
    build_word_ngram_index,
    compute_jaccard_from_sets,
    compute_word_ngram_set,
)


def _deterministic_concept_embedder(
    concept_vectors: dict[str, list[float]],
    fallback_dim: int = 8,
):
    """Build a fast deterministic embedding function mapping texts to concept vectors."""
    calls: list[list[str]] = []

    def _embed(texts: Sequence[str]) -> np.ndarray:
        calls.append(list(texts))
        rows: list[list[float]] = []
        for text in texts:
            low = text.lower()
            matched = None
            for key, vec in concept_vectors.items():
                if key in low:
                    matched = vec
                    break
            if matched is None:
                # Deterministic pseudo-orthogonal vector from text hash
                h = abs(hash(low))
                vec = [0.0] * fallback_dim
                vec[(h % (fallback_dim - 2)) + 2] = 1.0
                rows.append(vec)
            else:
                rows.append(list(matched))
        return np.asarray(rows, dtype=np.float32)

    _embed.calls = calls  # type: ignore[attr-defined]
    return _embed


class TestWordNgramAndTfidfIndices(unittest.TestCase):
    """Unit tests for reusable lexical retrieval representations."""

    def test_word_ngram_index_and_short_query_fallback(self) -> None:
        passages = {
            "p1": "Machine learning algorithms identify hidden patterns in large datasets.",
            "p2": "Coastal wetlands protect nearby cities from severe storm surges.",
            "p3": "Algorithms",
            "p4": "",
        }
        idx = build_word_ngram_index(passages, n=2)
        hits = idx.query("Machine learning algorithms detect patterns in large datasets.")
        self.assertEqual(hits[0]["doc_id"], "p1")
        self.assertGreater(hits[0]["word_ngram_similarity"], 0.4)

        # Short single-word query uses unigram fallback instead of returning empty
        short_hits = idx.query("algorithms", use_unigram_fallback=True)
        self.assertIn("p3", {h["doc_id"] for h in short_hits})
        self.assertIn("p1", {h["doc_id"] for h in short_hits})

        # Empty / whitespace / punctuation-only queries return []
        self.assertEqual(idx.query(""), [])
        self.assertEqual(idx.query("   \n\t  "), [])
        self.assertEqual(idx.query("... !!! ---"), [])

        # Jaccard helper consistency
        s1 = compute_word_ngram_set("a b c d", n=2)
        s2 = compute_word_ngram_set("a b c e", n=2)
        self.assertAlmostEqual(compute_jaccard_from_sets(s1, s2), 0.5, places=6)

    def test_tfidf_index_sparse_query_and_edge_cases(self) -> None:
        passages = {
            "p1": "Photosynthesis converts solar energy into chemical glucose within plant chloroplasts.",
            "p2": "Central banks adjust benchmark interest rates to stabilize consumer inflation.",
            "p3": "   ",
        }
        idx = build_tfidf_index(passages, ngram_range=(1, 2))
        hits = idx.query("Solar energy is turned into glucose by plant chloroplasts.", min_similarity=0.1)
        self.assertEqual(hits[0]["doc_id"], "p1")
        self.assertNotIn("p2", {h["doc_id"] for h in hits})
        self.assertEqual(idx.query(""), [])
        self.assertEqual(idx.query("zzzzunknownwordzzzz"), [])

        # Empty corpus handled safely
        empty_idx = build_tfidf_index({"a": "", "b": "   "})
        self.assertEqual(empty_idx.query("hello world"), [])


class TestMinHashLSHEmptyHandling(unittest.TestCase):
    """Ensure short/empty passages do not collide inside LSH buckets."""

    def test_short_and_empty_docs_do_not_collide(self) -> None:
        docs = {
            "empty_1": "",
            "empty_2": "   ",
            "short_1": "Hello",
            "normal_1": "Neural networks learn layered representations from training examples.",
        }
        idx = build_lsh_index(docs, threshold=0.2, num_perm=128, k=2)
        self.assertEqual(retrieve_candidates("", idx), [])
        self.assertEqual(retrieve_candidates("Hello", idx), [])
        self.assertEqual(retrieve_candidates("World", idx), [])
        normal_hits = retrieve_candidates(
            "Neural networks learn layered representations from large examples.", idx
        )
        self.assertEqual([h["doc_id"] for h in normal_hits], ["normal_1"])


class TestHybridRetrievalRegressions(unittest.TestCase):
    """Regression suite covering all 6 retrieval scenarios, caching, and config."""

    def setUp(self) -> None:
        clear_retrieval_cache()

    def tearDown(self) -> None:
        clear_retrieval_cache()

    def _build_fixture_corpus(self) -> tuple[dict[str, str], dict[str, list[float]]]:
        passages: dict[str, str] = {
            # Target passage for exact, light, moderate, heavy paraphrase cases
            "target_ml": (
                "Deep neural networks extract hierarchical patterns from large labeled datasets "
                "to perform automated image classification accurately."
            ),
            # Heavy-paraphrase target with zero shared bigrams with its query
            "target_dog": (
                "A canine runs swiftly over a grassy field every single morning."
            ),
            # Same-topic, different-meaning passage sharing "neural networks" & "datasets"
            "same_topic_ml": (
                "Governance committees audit neural networks and datasets for fairness, "
                "regulatory compliance, and algorithmic transparency in public agencies."
            ),
            # Distractor that deliberately shares a common bigram ("in the") with the heavy paraphrase
            "lsh_noise_distractor": (
                "Historical trade merchants exchanged copper coins and linen cloth in the coastal harbor."
            ),
            # Another unrelated distractor
            "unrelated_astro": (
                "Neutron stars rotate rapidly while emitting periodic beams of electromagnetic radiation."
            ),
        }
        # Fill past 200 passages so legacy non-exhaustive behavior is genuinely exercised
        for i in range(210):
            passages[f"filler_{i}"] = (
                f"Archival ledger entry {i} records municipal bridge inspection schedules, "
                f"timber maintenance budgets, and seasonal river gauge measurements."
            )

        concepts = {
            # Concept axis 0: image classification via deep learning
            "deep neural networks extract": [0.95, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "automated image classification": [0.95, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "artificial vision models automatically": [0.91, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "layered computational architectures learn": [0.89, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Same topic, different meaning -> moderate cosine (~0.52) with axis 0
            "governance committees audit neural": [0.52, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "public policy panels review machine": [0.52, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Concept axis 1: canine running in meadow
            "canine runs swiftly": [0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.0, 0.0],
            "dog sprints quickly": [0.0, 0.0, 0.95, 0.1, 0.0, 0.0, 0.0, 0.0],
            # Distractor on orthogonal axis
            "historical trade merchants": [0.0, 0.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0],
            "neutron stars rotate": [0.0, 0.0, 0.0, 0.0, 0.99, 0.0, 0.0, 0.0],
            "ancient pottery kilns": [0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.0, 0.0],
            "archival ledger entry": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.0],
        }
        return passages, concepts

    def test_all_six_scenarios_and_ranking_order(self) -> None:
        passages, concepts = self._build_fixture_corpus()
        embed_fn = _deterministic_concept_embedder(concepts)
        cfg = HybridRetrievalConfig(
            semantic_mode="adaptive",
            lsh_threshold=0.2,
            min_hybrid_score=0.08,
        )
        index, cache_hit = build_hybrid_retrieval_index(passages, config=cfg)
        self.assertFalse(cache_hit)

        exact_q = passages["target_ml"]
        light_q = (
            "Deep neural networks extract hierarchical patterns from huge labeled datasets "
            "to conduct automated image classification reliably."
        )
        moderate_q = (
            "Layered computational architectures learn multi-level representations from big "
            "annotated corpora for automated visual recognition tasks."
        )
        heavy_q = (
            "A dog sprints quickly across a green lawn at dawn in the open park."
        )
        unrelated_q = (
            "Ancient pottery kilns operated across Mediterranean settlements during the Bronze Age."
        )
        same_topic_q = (
            "Public policy panels review machine learning systems for ethical oversight and fairness."
        )

        # 1. Exact copy -> rank #1, semantic fallback skipped for efficiency!
        exact_cands, exact_stats = retrieve_hybrid_candidates(
            exact_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertEqual(exact_cands[0]["passage_id"], "target_ml")
        self.assertFalse(exact_stats["semantic_fallback_triggered"])
        self.assertEqual(len({c["passage_id"] for c in exact_cands}), len(exact_cands))

        # 2. Light rewrite -> rank #1
        light_cands, _ = retrieve_hybrid_candidates(
            light_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertEqual(light_cands[0]["passage_id"], "target_ml")

        # 3. Moderate paraphrase -> rank #1 via hybrid signals
        mod_cands, _ = retrieve_hybrid_candidates(
            moderate_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertEqual(mod_cands[0]["passage_id"], "target_ml")

        # 4. Heavy paraphrase -> semantic fallback recovers target_dog even if distractor shares bigram
        heavy_cands, heavy_stats = retrieve_hybrid_candidates(
            heavy_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertTrue(heavy_stats["semantic_fallback_triggered"])
        self.assertEqual(heavy_cands[0]["passage_id"], "target_dog")
        self.assertIn("semantic", heavy_cands[0]["sources"])

        # 5. Unrelated passage -> zero or very few candidates, no target false positives
        unrel_cands, _ = retrieve_hybrid_candidates(
            unrelated_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertEqual(unrel_cands, [])

        # 6. Same topic, different meaning -> ranks same_topic_ml above unrelated,
        # and scores target_ml strictly lower than exact/light/moderate matches to target_ml
        st_cands, _ = retrieve_hybrid_candidates(
            same_topic_q, index, config=cfg, embedding_fn=embed_fn
        )
        self.assertEqual(st_cands[0]["passage_id"], "same_topic_ml")
        self.assertLess(st_cands[0]["hybrid_score"], light_cands[0]["hybrid_score"])
        st_target_score_adaptive = next(
            (c["hybrid_score"] for c in st_cands if c["passage_id"] == "target_ml"), 0.0
        )
        self.assertLess(st_target_score_adaptive, mod_cands[0]["hybrid_score"])

        # Check ranking monotonicity across relevance tiers (using semantic_mode="always" for apples-to-apples scores)
        cfg_always = HybridRetrievalConfig(semantic_mode="always")
        s_exact, _ = retrieve_hybrid_candidates(exact_q, index, config=cfg_always, embedding_fn=embed_fn)
        s_light, _ = retrieve_hybrid_candidates(light_q, index, config=cfg_always, embedding_fn=embed_fn)
        s_mod, _ = retrieve_hybrid_candidates(moderate_q, index, config=cfg_always, embedding_fn=embed_fn)
        s_same, _ = retrieve_hybrid_candidates(same_topic_q, index, config=cfg_always, embedding_fn=embed_fn)
        self.assertGreater(s_exact[0]["hybrid_score"], s_light[0]["hybrid_score"])
        self.assertGreater(s_light[0]["hybrid_score"], s_mod[0]["hybrid_score"])
        same_target_score = next(
            (c["hybrid_score"] for c in s_same if c["passage_id"] == "target_ml"), 0.0
        )
        self.assertGreater(s_mod[0]["hybrid_score"], same_target_score)

    def test_fallback_runs_even_when_lsh_returns_unrelated_candidate(self) -> None:
        """Core regression: LSH returning a weak noise hit must NOT suppress fallback."""
        passages = {
            "noise": (
                "in the quiet harbor old wooden boats gently swayed beside stone docks"
            ),
            "true_paraphrase": (
                "A canine runs swiftly across a bright green pasture every day."
            ),
        }
        # Pad > 200 passages so legacy does not fall back to exhaustive scan
        for i in range(210):
            passages[f"bg_{i}"] = (
                f"Document record {i} summarizes annual botanical garden rainfall totals."
            )

        # Add enough shared boilerplate bigrams so legacy LSH deterministically returns >= 1 noise hit
        passages["noise"] = (
            "in the morning hours at the edge of town old boats swayed near quiet stone docks"
        )
        query = (
            "in the morning hours at the edge of town a dog sprints fast over a grassy meadow"
        )
        lsh_idx = build_lsh_index(passages, threshold=0.2, num_perm=128, k=2)
        legacy_cands, legacy_lsh_hits = _candidate_ids_legacy(query, passages, lsh_idx)
        self.assertGreater(legacy_lsh_hits, 0)
        legacy_ids = {c["passage_id"] for c in legacy_cands}
        self.assertNotIn("true_paraphrase", legacy_ids)

        # Hybrid retrieval STILL triggers lexical & semantic fallback and finds true_paraphrase!
        concepts = {
            "dog sprints fast": [1.0, 0.0, 0.0, 0.0],
            "canine runs swiftly": [0.98, 0.05, 0.0, 0.0],
            "wooden boats swayed": [0.0, 1.0, 0.0, 0.0],
            "botanical garden rainfall": [0.0, 0.0, 1.0, 0.0],
        }
        embed_fn = _deterministic_concept_embedder(concepts, fallback_dim=4)
        cfg = HybridRetrievalConfig(lsh_threshold=0.2, semantic_mode="adaptive")
        h_idx, _ = build_hybrid_retrieval_index(passages, config=cfg)
        h_cands, h_stats = retrieve_hybrid_candidates(
            query, h_idx, config=cfg, embedding_fn=embed_fn
        )
        self.assertTrue(h_stats["lexical_fallback_triggered"])
        self.assertTrue(h_stats["semantic_fallback_triggered"])
        self.assertEqual(h_cands[0]["passage_id"], "true_paraphrase")
        self.assertEqual(len({c["passage_id"] for c in h_cands}), len(h_cands))

    def test_index_and_embedding_caching(self) -> None:
        passages, concepts = self._build_fixture_corpus()
        embed_fn = _deterministic_concept_embedder(concepts)
        cfg = HybridRetrievalConfig(semantic_mode="always", use_cache=True)

        idx1, hit1 = build_hybrid_retrieval_index(passages, config=cfg)
        idx2, hit2 = build_hybrid_retrieval_index(passages, config=cfg)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertIs(idx1, idx2)

        # Changing any passage invalidates the cache key automatically
        modified = dict(passages)
        modified["target_ml"] = "Updated passage content for cache invalidation verification."
        idx3, hit3 = build_hybrid_retrieval_index(modified, config=cfg)
        self.assertFalse(hit3)
        self.assertIsNot(idx1, idx3)

        # Passage embeddings encoded only ONCE across multiple queries
        retrieve_hybrid_candidates("dog sprints quickly", idx1, config=cfg, embedding_fn=embed_fn)
        retrieve_hybrid_candidates("neutron stars rotate", idx1, config=cfg, embedding_fn=embed_fn)
        corpus_encode_calls = [c for c in embed_fn.calls if len(c) == len(passages)]
        self.assertEqual(len(corpus_encode_calls), 1)

        clear_retrieval_cache()
        _, hit4 = build_hybrid_retrieval_index(passages, config=cfg)
        self.assertFalse(hit4)

    def test_empty_and_short_queries_and_config_validation(self) -> None:
        passages = {
            "p1": "Climate change intensifies coastal flooding across vulnerable islands.",
            "p2": "Photosynthesis",
            "p3": "",
        }
        cfg = HybridRetrievalConfig(semantic_mode="off")
        idx, _ = build_hybrid_retrieval_index(passages, config=cfg)

        for empty_q in ("", "   ", "\n\t", "!?.,"):
            cands, stats = retrieve_hybrid_candidates(empty_q, idx, config=cfg)
            self.assertEqual(cands, [])
            self.assertTrue(stats["is_empty_query"])

        short_cands, short_stats = retrieve_hybrid_candidates("Photosynthesis", idx, config=cfg)
        self.assertTrue(short_stats["is_short_query"])
        self.assertEqual(short_cands[0]["passage_id"], "p2")

        with self.assertRaises(ValueError):
            HybridRetrievalConfig(lsh_threshold=1.0)
        with self.assertRaises(ValueError):
            HybridRetrievalConfig(semantic_mode="invalid")
        with self.assertRaises(ValueError):
            HybridRetrievalConfig(max_candidates_per_sentence=0)

    def test_analyze_essay_integration_stats_and_no_duplicates(self) -> None:
        refs = [
            {
                "id": "r1",
                "filename": "ml.txt",
                "content": "Locality sensitive hashing accelerates near-duplicate retrieval across large corpora.",
            },
            {
                "id": "r2",
                "filename": "dog.txt",
                "content": "A canine runs swiftly over a grassy field each morning.",
            },
        ]
        essay = (
            "Locality sensitive hashing accelerates near-duplicate retrieval across large corpora. "
            "A dog sprints quickly across a green lawn every day. "
            "Quantum mechanics describes subatomic particles mathematically."
        )
        concepts = {
            "locality sensitive hashing": [1.0, 0.0, 0.0, 0.0],
            "canine runs swiftly": [0.0, 1.0, 0.0, 0.0],
            "dog sprints quickly": [0.0, 0.96, 0.0, 0.0],
            "quantum mechanics describes": [0.0, 0.0, 1.0, 0.0],
        }
        embed_fn = _deterministic_concept_embedder(concepts, fallback_dim=4)

        def fake_features(pairs, **kwargs):
            del kwargs
            rows = []
            for s, r in pairs:
                if "Locality" in s and "Locality" in r:
                    vals = [1.0, 1.0, 1.0, 1.0, 1.0]
                elif "dog" in s and "canine" in r:
                    vals = [0.0, 0.0, 0.1, 0.92, 0.0]
                else:
                    vals = [0.0, 0.0, 0.0, 0.05, 0.0]
                rows.append(dict(zip(FEATURE_COLUMNS, vals)))
            return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

        with patch("src.integration.extract_pair_features", side_effect=fake_features):
            res = analyze_essay(
                essay,
                refs,
                model_bundles={},
                embedding_fn=embed_fn,
            )

        stats = res["retrieval_stats"]
        for required_key in (
            "retrieval_mode",
            "total_reference_passages",
            "total_lsh_candidates",
            "avg_lsh_candidates_per_sentence",
            "lsh_candidate_reduction_pct",
            "total_hybrid_candidates",
            "avg_hybrid_candidates_per_sentence",
            "hybrid_candidate_reduction_pct",
            "lexical_fallback_triggers",
            "semantic_fallback_triggers",
            "cache_hit",
            "evaluated_pairs",
            "index_build_time_sec",
            "retrieval_time_sec",
            "avg_retrieval_time_ms",
        ):
            self.assertIn(required_key, stats)

        self.assertEqual(stats["retrieval_mode"], "hybrid")
        self.assertEqual(res["sentences"][0]["category"], "exact match")
        self.assertEqual(res["sentences"][1]["category"], "potential paraphrase")
        self.assertEqual(res["sentences"][2]["category"], "no significant match")


class TestHybridRetrievalRealSBERT(unittest.TestCase):
    """Real Sentence-BERT end-to-end check on heavy paraphrase recovery."""

    def test_real_sbert_recovers_heavy_paraphrase(self) -> None:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            self.skipTest("sentence-transformers not installed.")

        clear_retrieval_cache()
        passages = {
            "target": "A canine runs swiftly across a grassy meadow every morning.",
            "unrelated_1": "Central banks raised overnight lending rates to curb inflation.",
            "unrelated_2": "Volcanic basalt forms dark oceanic crust beneath deep trenches.",
            "noise": "In the morning hours commuters gathered at the railway platform.",
        }
        cfg = HybridRetrievalConfig(semantic_mode="adaptive")
        idx, _ = build_hybrid_retrieval_index(passages, config=cfg)
        cands, stats = retrieve_hybrid_candidates(
            "In the morning hours a dog sprints rapidly over a green field.",
            idx,
            config=cfg,
        )
        self.assertTrue(stats["semantic_fallback_triggered"])
        self.assertEqual(cands[0]["passage_id"], "target")
        self.assertGreater(cands[0]["semantic_similarity"], 0.65)
        self.assertNotIn("unrelated_1", {c["passage_id"] for c in cands})
        clear_retrieval_cache()


if __name__ == "__main__":
    unittest.main()
