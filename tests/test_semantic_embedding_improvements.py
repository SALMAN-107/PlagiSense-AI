"""Regression tests for improved Sentence-BERT embedding & semantic similarity handling."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.classifier import load_model_bundle, predict_similarity_type
from src.integration import (
    HybridRetrievalConfig,
    analyze_essay,
    clear_retrieval_cache,
)
from src.semantic_detection import (
    DEFAULT_SBERT_MODEL,
    FEATURE_COLUMNS,
    calculate_batch_semantic_similarity,
    calculate_semantic_similarity,
    chunk_text_for_embedding,
    clear_embedding_cache,
    cosine_similarity_from_embeddings,
    cosine_similarity_matrix,
    extract_pair_features,
    generate_embeddings,
    get_embedding_cache_stats,
    get_model_info,
    load_sbert_model,
    normalize_embeddings_l2,
    rank_candidates_by_semantics,
    verify_sbert_model,
)


class TestSemanticEmbeddingUnit(unittest.TestCase):
    """Fast deterministic unit tests for normalization, cosine, chunking, and validation."""

    def test_l2_normalization_and_exact_cosine_math(self) -> None:
        arr = np.array([[3.0, 4.0], [0.0, 0.0], [np.nan, np.inf]], dtype=np.float32)
        normed = normalize_embeddings_l2(arr)
        self.assertAlmostEqual(float(np.linalg.norm(normed[0])), 1.0, places=5)
        self.assertEqual(float(np.linalg.norm(normed[1])), 0.0)
        self.assertEqual(float(np.linalg.norm(normed[2])), 0.0)
        self.assertTrue(np.all(np.isfinite(normed)))

        # Unnormalized inputs still produce mathematically exact cosine similarity
        self.assertAlmostEqual(
            cosine_similarity_from_embeddings(
                np.array([2.0, 0.0]), np.array([5.0, 0.0])
            ),
            1.0,
            places=5,
        )
        self.assertAlmostEqual(
            cosine_similarity_from_embeddings(
                np.array([1.0, 0.0]), np.array([-1.0, 0.0])
            ),
            -1.0,
            places=5,
        )
        self.assertEqual(
            cosine_similarity_from_embeddings(
                np.array([0.0, 0.0]), np.array([1.0, 2.0])
            ),
            0.0,
        )
        self.assertEqual(
            cosine_similarity_from_embeddings(
                np.array([np.nan, 1.0]), np.array([1.0, 2.0])
            ),
            0.0,
        )
        with self.assertRaises(ValueError):
            cosine_similarity_from_embeddings(np.array([1.0, 2.0]), np.array([1.0]))

        mat = cosine_similarity_matrix(
            np.array([[3.0, 0.0], [0.0, 5.0]]),
            np.array([[0.0, 4.0], [2.0, 0.0]]),
        )
        self.assertEqual(mat.shape, (2, 2))
        self.assertAlmostEqual(float(mat[0, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(mat[1, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(mat[0, 0]), 0.0, places=5)

    def test_chunking_handles_empty_short_long_and_run_on_texts(self) -> None:
        self.assertEqual(chunk_text_for_embedding(""), [])
        self.assertEqual(chunk_text_for_embedding("   \n\t "), [])
        self.assertEqual(chunk_text_for_embedding("!!! ... ---"), [])
        self.assertEqual(chunk_text_for_embedding(None), [])

        short = "Short academic sentence."
        self.assertEqual(chunk_text_for_embedding(short, max_words=150), [short])

        # Multi-sentence long document produces overlapping chunks preserving tail content
        sentences = [f"Sentence number {i} discusses paleontology and fossil records." for i in range(60)]
        long_doc = " ".join(sentences)
        chunks = chunk_text_for_embedding(long_doc, max_words=100, overlap_words=20)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c.split()) <= 100 for c in chunks))
        self.assertIn("Sentence number 59", chunks[-1])

        # Single oversized run-on sentence splits cleanly via sliding window
        run_on = " ".join(f"word{i}" for i in range(260))
        ro_chunks = chunk_text_for_embedding(run_on, max_words=100, overlap_words=20)
        self.assertGreaterEqual(len(ro_chunks), 3)
        self.assertIn("word259", ro_chunks[-1])

        with self.assertRaises(ValueError):
            chunk_text_for_embedding("hello world", max_words=0)
        with self.assertRaises(ValueError):
            chunk_text_for_embedding("hello world", max_words=10, overlap_words=10)

    def test_model_verification_rejects_bad_name_or_dimension(self) -> None:
        with self.assertRaises(ValueError):
            load_sbert_model("")
        with self.assertRaises(ValueError):
            load_sbert_model("   ")

        class _WrongDimModel:
            max_seq_length = 256
            device = "cpu"

            def get_embedding_dimension(self) -> int:
                return 768

        with self.assertRaisesRegex(RuntimeError, "expected 384"):
            verify_sbert_model(_WrongDimModel(), DEFAULT_SBERT_MODEL)


class TestSemanticEmbeddingRealSBERT(unittest.TestCase):
    """Integration tests on real all-MiniLM-L6-v2 verifying caching, long docs, and accuracy."""

    def setUp(self) -> None:
        clear_embedding_cache()
        clear_retrieval_cache()

    def tearDown(self) -> None:
        clear_embedding_cache()
        clear_retrieval_cache()

    def test_model_info_matches_saved_classifier_configs(self) -> None:
        info = get_model_info(DEFAULT_SBERT_MODEL)
        self.assertEqual(info["model_name"], "all-MiniLM-L6-v2")
        self.assertEqual(info["embedding_dimension"], 384)
        self.assertEqual(info["max_seq_length"], 256)
        self.assertTrue(info["verified"])

    def test_single_and_batch_empty_and_punct_consistency(self) -> None:
        single_empty = generate_embeddings("")
        single_punct = generate_embeddings("!!! ...")
        batch_embs = generate_embeddings(
            ["Machine learning identifies patterns.", "", "   ", "!!! ...", None]
        )
        self.assertEqual(single_empty.shape, (384,))
        self.assertEqual(float(np.linalg.norm(single_empty)), 0.0)
        self.assertEqual(float(np.linalg.norm(single_punct)), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(batch_embs[0])), 1.0, places=5)
        for idx in (1, 2, 3, 4):
            self.assertEqual(float(np.linalg.norm(batch_embs[idx])), 0.0)

        # Two punctuation-only strings must score 0.0 (previously scored 0.6311!)
        self.assertEqual(calculate_semantic_similarity("!!!", "..."), 0.0)
        self.assertEqual(calculate_semantic_similarity("", ""), 0.0)
        self.assertEqual(calculate_semantic_similarity("   ", "valid sentence"), 0.0)

    def test_embedding_cache_avoids_repeated_model_encodes(self) -> None:
        model = load_sbert_model(DEFAULT_SBERT_MODEL)
        texts = [
            "Deep neural networks extract hierarchical visual features.",
            "Coastal ecosystems buffer shorelines against severe storms.",
        ]
        with patch.object(model, "encode", wraps=model.encode) as spy:
            e1 = generate_embeddings(texts, use_cache=True)
            self.assertEqual(spy.call_count, 1)
            e2 = generate_embeddings(texts, use_cache=True)
            self.assertEqual(spy.call_count, 1)  # zero extra forward passes!
            np.testing.assert_allclose(e1, e2, atol=1e-6)

            # Mutating returned array must not corrupt cache
            e1[0, 0] = 999.0
            e3 = generate_embeddings(texts[0], use_cache=True)
            self.assertNotEqual(float(e3[0]), 999.0)

        stats = get_embedding_cache_stats()
        self.assertGreater(stats["hits"], 0)
        self.assertGreater(stats["hit_rate"], 0.0)

    def test_long_document_chunking_recovers_embedded_and_tail_matches(self) -> None:
        filler_a = " ".join(["Medieval cathedral masonry used limestone blocks."] * 45)
        filler_b = " ".join(["Commercial fishing fleets operate near northern fjords."] * 45)
        target = "Deep neural networks accurately classify medical radiology scans."
        doc_a = f"{filler_a} {target}"
        doc_b = f"{filler_b} {target}"

        # Short query copied at the end of a long document (>270 words)
        sim_query_in_long = calculate_semantic_similarity(target, doc_a)
        self.assertGreater(sim_query_in_long, 0.55)

        # Two long documents sharing an identical passage after word 270
        sim_shared_tail = calculate_semantic_similarity(doc_a, doc_b)
        self.assertGreater(sim_shared_tail, 0.55)

        # Two completely unrelated long documents stay low
        sim_long_unrelated = calculate_semantic_similarity(filler_a, filler_b)
        self.assertLess(sim_long_unrelated, 0.30)

        # Long-document embedding itself is unit-normalized and deterministic
        doc_emb = generate_embeddings(doc_a)
        self.assertEqual(doc_emb.shape, (384,))
        self.assertAlmostEqual(float(np.linalg.norm(doc_emb)), 1.0, places=5)

    def test_semantic_ranking_and_classifier_compatibility(self) -> None:
        base = "Locality sensitive hashing accelerates near-duplicate retrieval across large document collections."
        exact = base
        paraphrase = "Fast hash-based bucketing speeds up finding very similar texts inside massive document libraries."
        related = "Information retrieval courses cover inverted indices, BM25 scoring, and web crawling ethics."
        unrelated = "Artisan bakers ferment sourdough starters overnight inside humid wooden proofing cabinets."

        ranked = rank_candidates_by_semantics(
            base,
            {
                "exact": exact,
                "paraphrase": paraphrase,
                "related": related,
                "unrelated": unrelated,
            },
        )
        ids = [item["doc_id"] for item in ranked]
        scores = {item["doc_id"]: item["semantic_similarity"] for item in ranked}
        self.assertEqual(ids[0], "exact")
        self.assertEqual(ids[1], "paraphrase")
        self.assertGreater(scores["exact"], 0.99)
        self.assertGreater(scores["paraphrase"], scores["related"])
        self.assertGreater(scores["related"], scores["unrelated"])
        self.assertLess(scores["unrelated"], 0.30)

        # Verify seamless compatibility with extract_pair_features and both saved classifiers
        feats = extract_pair_features([(base, exact), (base, unrelated)])
        self.assertEqual(list(feats.columns), FEATURE_COLUMNS)
        self.assertEqual(len(feats), 2)

        for name in ("plagiarism_classifier", "paraphrase_classifier"):
            bundle = load_model_bundle(f"models/{name}_bundle.joblib")
            preds = predict_similarity_type(feats, model_bundle=bundle)
            self.assertEqual(len(preds), 2)
            self.assertIn("semantic_similarity", preds[0])

    def test_analyze_essay_reuses_cached_embeddings(self) -> None:
        refs = [
            {
                "id": "r1",
                "filename": "source.txt",
                "content": "A canine runs swiftly over a grassy field each morning.",
            }
        ]
        essay = "A dog sprints quickly across a green lawn every day."
        cfg = HybridRetrievalConfig(semantic_mode="adaptive")
        res = analyze_essay(essay, refs, model_bundles={}, retrieval_config=cfg)
        self.assertEqual(res["sentences"][0]["category"], "potential paraphrase")
        stats = get_embedding_cache_stats()
        # Downstream extract_pair_features must hit the cache populated during retrieval
        self.assertGreater(stats["hits"], 0)


if __name__ == "__main__":
    unittest.main()
