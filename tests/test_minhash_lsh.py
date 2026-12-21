"""Unit and integration tests for Module 3 (src/minhash_lsh.py)."""

import unittest
from pathlib import Path

import pandas as pd
from datasketch import MinHashLSH

from src.minhash_lsh import (
    LSHIndexBundle,
    benchmark_retrieval_approaches,
    build_lsh_index,
    compare_minhash_signatures,
    estimate_jaccard,
    generate_minhash,
    generate_shingles,
    retrieve_candidates,
    sweep_lsh_thresholds,
)


class TestMinHashLSHUnit(unittest.TestCase):
    """Unit tests covering shingling, MinHash, MinHashLSH, and retrieval benchmarking."""

    def test_generate_shingles_exact_example(self) -> None:
        shingles = generate_shingles("Machine learning analyzes data", k=2)
        self.assertEqual(
            shingles,
            {"Machine learning", "learning analyzes", "analyzes data"},
        )

    def test_generate_shingles_edge_cases(self) -> None:
        self.assertEqual(generate_shingles("", k=2), set())
        self.assertEqual(generate_shingles(None, k=2), set())
        self.assertEqual(generate_shingles("singleword", k=2), set())
        self.assertEqual(
            generate_shingles("Hello, World! Hello...", k=2, lowercase=True, strip_punctuation=True),
            {"hello world", "world hello"},
        )
        with self.assertRaises(ValueError):
            generate_shingles("abc def", k=0)

    def test_generate_minhash_and_jaccard_estimation(self) -> None:
        t1 = "Data mining and natural language processing enable plagiarism detection systems."
        t2 = "Data mining and natural language processing enable paraphrase detection systems."
        t3 = "Quantum mechanics explores subatomic particles and wave functions."

        mh1 = generate_minhash(t1, num_perm=128, k=2, lowercase=True, strip_punctuation=True)
        mh1_copy = generate_minhash(t1, num_perm=128, k=2, lowercase=True, strip_punctuation=True)
        mh2 = generate_minhash(t2, num_perm=128, k=2, lowercase=True, strip_punctuation=True)
        mh3 = generate_minhash(t3, num_perm=128, k=2, lowercase=True, strip_punctuation=True)

        self.assertEqual(len(mh1), 128)
        self.assertAlmostEqual(estimate_jaccard(mh1, mh1_copy), 1.0, places=5)
        self.assertGreater(estimate_jaccard(mh1, mh2), 0.5)
        self.assertLess(estimate_jaccard(mh1, mh3), 0.1)

        cmp_res = compare_minhash_signatures(
            t1, t2, num_perm=256, k=2, lowercase=True, strip_punctuation=True
        )
        self.assertEqual(cmp_res["num_perm"], 256)
        self.assertLess(cmp_res["abs_error"], 0.15)

    def test_build_lsh_index_and_retrieve_candidates(self) -> None:
        refs = {
            "ref_1": "Machine learning algorithms analyze large collections of academic essays efficiently.",
            "ref_2": "Locality sensitive hashing accelerates near-duplicate document retrieval in big data.",
            "ref_3": "Mediterranean cuisine relies heavily on olive oil, fresh tomatoes, and basil.",
        }
        index = build_lsh_index(refs, threshold=0.3, num_perm=128, k=2)
        self.assertIsInstance(index, LSHIndexBundle)
        self.assertEqual(len(index), 3)
        self.assertIn("ref_1", index)

        query = "Machine learning algorithms analyze large collections of student essays rapidly."
        candidates = retrieve_candidates(
            query, index, top_k=5, include_exact_jaccard=True
        )
        self.assertTrue(any(c["doc_id"] == "ref_1" for c in candidates))
        self.assertEqual(candidates[0]["doc_id"], "ref_1")
        self.assertEqual(candidates[0]["rank"], 1)
        self.assertGreater(candidates[0]["estimated_jaccard"], 0.3)
        self.assertIn("exact_jaccard", candidates[0])

    def test_retrieve_candidates_accepts_raw_minhashlsh(self) -> None:
        raw_lsh = MinHashLSH(threshold=0.4, num_perm=64)
        mh = generate_minhash("neural network plagiarism detector model", num_perm=64, k=2, lowercase=True, strip_punctuation=True)
        raw_lsh.insert("doc_raw", mh)

        hits = retrieve_candidates(
            "neural network plagiarism detector model",
            raw_lsh,
            k=2,
            lowercase=True,
            strip_punctuation=True,
        )
        self.assertEqual([h["doc_id"] for h in hits], ["doc_raw"])
        self.assertIsNone(hits[0]["estimated_jaccard"])

    def test_benchmark_and_threshold_sweep(self) -> None:
        refs = {
            f"r_{i}": f"Unrelated topic number {i} discussing astronomy stars planets galaxies."
            for i in range(40)
        }
        refs["target_a"] = "Locality sensitive hashing reduces candidate comparisons in plagiarism retrieval."
        queries = [("q1", "Locality sensitive hashing reduces candidate comparisons in essay retrieval.")]
        rel = {"q1": {"target_a"}}

        bench = benchmark_retrieval_approaches(
            refs, queries, relevant_doc_ids=rel, threshold=0.3, num_perm=128, k=2
        )
        self.assertEqual(len(bench), 4)
        lsh_row = bench[bench["approach"] == "MinHash + LSH (Bucket Retrieval)"].iloc[0]
        self.assertGreater(lsh_row["candidate_reduction_pct"], 80.0)
        self.assertEqual(lsh_row["known_similar_recall"], 1.0)

        sweep = sweep_lsh_thresholds(
            refs, queries, relevant_doc_ids=rel, thresholds=(0.2, 0.5, 0.8), num_perm=128, k=2
        )
        self.assertEqual(len(sweep), 3)
        self.assertTrue((sweep["candidate_reduction_pct"] >= 0).all())


class TestMinHashLSHModule1Integration(unittest.TestCase):
    """Integration check against Module 1 prepared datasets."""

    def test_module1_verbatim_and_low_obfuscation_retrieval(self) -> None:
        test_csv = Path("datasets/test/plagiarism_test.csv")
        if not test_csv.exists():
            self.skipTest("Module 1 plagiarism_test.csv not found.")

        df = pd.read_csv(test_csv)
        verbatim = df[df["fine_label"] == "artificial_none"].head(5)
        low_obf = df[df["fine_label"] == "artificial_low"].head(15)
        neg = df[df["label"] == 0].head(130)
        sub = pd.concat([verbatim, low_obf, neg], ignore_index=True)

        index = build_lsh_index(
            sub,
            threshold=0.25,
            num_perm=128,
            k=2,
            id_col="pair_id",
            text_col="text_a_norm",
        )
        verbatim_hits = 0
        for row in verbatim.itertuples(index=False):
            cands = retrieve_candidates(row.text_b_norm, index)
            if any(c["doc_id"] == row.pair_id for c in cands):
                verbatim_hits += 1
        self.assertEqual(verbatim_hits, 5)

        # Also check that high-overlap low-obfuscation items are retrieved with substantial reduction
        low_hits = 0
        for row in low_obf.itertuples(index=False):
            cands = retrieve_candidates(row.text_b_norm, index)
            if any(c["doc_id"] == row.pair_id for c in cands):
                low_hits += 1
            self.assertLess(len(cands), len(sub) * 0.25)
        self.assertGreaterEqual(low_hits, 5)


if __name__ == "__main__":
    unittest.main()
