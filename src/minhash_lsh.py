"""MinHash signatures and Locality-Sensitive Hashing for scalable candidate retrieval.

Module 3 of PlagiSense AI:
- Task 1: Word-based k-shingling (`generate_shingles`)
- Task 2: MinHash signature generation & Jaccard estimation (`generate_minhash`)
- Task 3: MinHashLSH indexing & candidate retrieval (`build_lsh_index`, `retrieve_candidates`)
- Task 4: Benchmarking Brute-Force vs MinHash (linear) vs MinHash + LSH on Module 1 corpora

Note: LSH is a candidate retrieval stage, not a final plagiarism classifier. Retrieved
candidate document IDs and similarity estimates are passed downstream to detailed
exact-matching, TF-IDF/Jaccard, and Sentence-BERT semantic detection modules.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

_WORD_TOKEN_RE = re.compile(r"\w+")


def _tokenize_words(
    text: Any,
    *,
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> list[str]:
    """Tokenize input text into words for k-shingling."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    s = str(text)
    if lowercase:
        s = s.lower()
    if strip_punctuation:
        return _WORD_TOKEN_RE.findall(s)
    return s.split()


def generate_shingles(
    text: Any,
    k: int = 2,
    *,
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> set[str]:
    """Convert a document into a set of word-based k-shingles.

    Example:
        >>> sorted(generate_shingles("Machine learning analyzes data", k=2))
        ['Machine learning', 'analyzes data', 'learning analyzes']
    """
    if k < 1:
        raise ValueError(f"Shingle size k must be >= 1, got {k}")
    words = _tokenize_words(text, lowercase=lowercase, strip_punctuation=strip_punctuation)
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def exact_jaccard(shingles_a: set[str], shingles_b: set[str]) -> float:
    """Compute exact Jaccard similarity |A & B| / |A | B| between two shingle sets."""
    if not shingles_a and not shingles_b:
        return 0.0
    union_len = len(shingles_a | shingles_b)
    if union_len == 0:
        return 0.0
    return float(len(shingles_a & shingles_b) / union_len)


def generate_minhash_from_shingles(
    shingles: Iterable[str],
    num_perm: int = 128,
) -> MinHash:
    """Create a Datasketch MinHash signature from a precomputed collection of shingles."""
    if num_perm < 1:
        raise ValueError(f"num_perm must be >= 1, got {num_perm}")
    mh = MinHash(num_perm=num_perm)
    encoded = [s.encode("utf-8", errors="replace") for s in shingles]
    if encoded:
        mh.update_batch(encoded)
    return mh


def generate_minhash(
    text: Any,
    num_perm: int = 128,
    *,
    k: int = 2,
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> MinHash:
    """Generate a Datasketch MinHash signature directly from raw or normalized text."""
    shingles = generate_shingles(
        text,
        k=k,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
    )
    return generate_minhash_from_shingles(shingles, num_perm=num_perm)


def estimate_jaccard(mh_a: MinHash, mh_b: MinHash) -> float:
    """Estimate Jaccard similarity from two MinHash signatures."""
    return float(mh_a.jaccard(mh_b))


def compare_minhash_signatures(
    text_a: str,
    text_b: str,
    num_perm: int = 128,
    *,
    k: int = 2,
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> dict[str, Any]:
    """Compare two texts using exact shingle Jaccard vs MinHash estimated Jaccard."""
    sh_a = generate_shingles(
        text_a, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    sh_b = generate_shingles(
        text_b, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
    )
    mh_a = generate_minhash_from_shingles(sh_a, num_perm=num_perm)
    mh_b = generate_minhash_from_shingles(sh_b, num_perm=num_perm)
    exact_sim = exact_jaccard(sh_a, sh_b)
    est_sim = estimate_jaccard(mh_a, mh_b)
    return {
        "num_perm": num_perm,
        "k": k,
        "shingle_count_a": len(sh_a),
        "shingle_count_b": len(sh_b),
        "exact_jaccard": exact_sim,
        "estimated_jaccard": est_sim,
        "abs_error": abs(exact_sim - est_sim),
    }


@dataclass
class LSHIndexBundle:
    """Container holding a MinHashLSH index, stored MinHash signatures, and indexing config."""

    lsh: MinHashLSH
    minhashes: dict[str, MinHash]
    shingles: dict[str, set[str]] = field(default_factory=dict)
    threshold: float = 0.5
    num_perm: int = 128
    k: int = 2
    lowercase: bool = True
    strip_punctuation: bool = True
    build_time_sec: float = 0.0

    def query(self, minhash: MinHash) -> list[str]:
        """Delegate LSH bucket lookup directly to the underlying MinHashLSH index."""
        return [str(doc_id) for doc_id in self.lsh.query(minhash)]

    def insert(self, doc_id: str, minhash: MinHash, shingles: set[str] | None = None) -> None:
        """Insert an additional document signature into the index."""
        key = str(doc_id)
        self.lsh.insert(key, minhash)
        self.minhashes[key] = minhash
        if shingles is not None:
            self.shingles[key] = shingles

    def __len__(self) -> int:
        return len(self.minhashes)

    def __contains__(self, doc_id: object) -> bool:
        return str(doc_id) in self.minhashes


def _coerce_reference_documents(
    reference_documents: Mapping[str, str] | Iterable[tuple[str, str]] | pd.DataFrame,
    id_col: str | None = None,
    text_col: str | None = None,
) -> list[tuple[str, str]]:
    """Normalize dict, iterable of (doc_id, text), or DataFrame inputs into [(doc_id, text)]."""
    if isinstance(reference_documents, pd.DataFrame):
        df = reference_documents
        if id_col is None:
            for cand in ("doc_id", "pair_id", "source_doc_id"):
                if cand in df.columns:
                    id_col = cand
                    break
        if text_col is None:
            for cand in ("text", "text_a_norm", "text_a"):
                if cand in df.columns:
                    text_col = cand
                    break
        if id_col is None or text_col is None:
            raise ValueError(
                "Could not infer id_col and text_col from DataFrame; pass them explicitly."
            )
        return [
            (str(doc_id), "" if pd.isna(txt) else str(txt))
            for doc_id, txt in zip(df[id_col], df[text_col])
        ]

    if isinstance(reference_documents, Mapping):
        return [(str(k), "" if v is None else str(v)) for k, v in reference_documents.items()]

    return [(str(doc_id), "" if txt is None else str(txt)) for doc_id, txt in reference_documents]


def build_lsh_index(
    reference_documents: Mapping[str, str] | Iterable[tuple[str, str]] | pd.DataFrame,
    threshold: float = 0.5,
    num_perm: int = 128,
    *,
    k: int = 2,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    store_shingles: bool = True,
    skip_empty_shingles: bool = True,
    weights: tuple[float, float] = (0.5, 0.5),
    id_col: str | None = None,
    text_col: str | None = None,
) -> LSHIndexBundle:
    """Build a Datasketch MinHashLSH index over reference documents.

    Args:
        reference_documents: Mapping `{doc_id: text}`, iterable of `(doc_id, text)`,
            or a DataFrame containing document IDs and text.
        threshold: Jaccard similarity threshold in (0, 1) controlling LSH banding.
        num_perm: Number of hash permutations per MinHash signature.
        k: Word shingle size.
        lowercase: Whether to lowercase tokens before shingling.
        strip_punctuation: Whether to tokenize with `\\w+` (strips punctuation).
        store_shingles: Retain shingle sets in the bundle for downstream exact checks.
        skip_empty_shingles: Avoid inserting empty shingle sets into LSH buckets
            (prevents short/empty texts from colliding with each other at 1.0 similarity).
        weights: False-positive / false-negative trade-off weights for `MinHashLSH`.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"LSH threshold must lie strictly in (0, 1), got {threshold}")

    docs = _coerce_reference_documents(
        reference_documents, id_col=id_col, text_col=text_col
    )
    t0 = time.perf_counter()
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, weights=weights)
    minhashes: dict[str, MinHash] = {}
    shingles_map: dict[str, set[str]] = {}

    for doc_id, text in docs:
        if doc_id in minhashes:
            continue
        sh = generate_shingles(
            text, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
        )
        mh = generate_minhash_from_shingles(sh, num_perm=num_perm)
        if sh or not skip_empty_shingles:
            lsh.insert(doc_id, mh)
        minhashes[doc_id] = mh
        if store_shingles:
            shingles_map[doc_id] = sh

    elapsed = time.perf_counter() - t0
    return LSHIndexBundle(
        lsh=lsh,
        minhashes=minhashes,
        shingles=shingles_map,
        threshold=threshold,
        num_perm=num_perm,
        k=k,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        build_time_sec=elapsed,
    )


def retrieve_candidates(
    text: str,
    lsh_index: LSHIndexBundle | MinHashLSH,
    *,
    top_k: int | None = None,
    min_similarity: float = 0.0,
    include_exact_jaccard: bool = False,
    k: int = 2,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    query_shingles: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Query an LSH index and return deduplicated candidate document IDs with estimates."""
    if isinstance(lsh_index, LSHIndexBundle):
        q_shingles = (
            query_shingles
            if query_shingles is not None
            else generate_shingles(
                text,
                k=lsh_index.k,
                lowercase=lsh_index.lowercase,
                strip_punctuation=lsh_index.strip_punctuation,
            )
        )
        if not q_shingles:
            return []
        query_mh = generate_minhash_from_shingles(
            q_shingles, num_perm=lsh_index.num_perm
        )
        raw_hits = list(
            dict.fromkeys(str(doc_id) for doc_id in lsh_index.lsh.query(query_mh))
        )
        results: list[dict[str, Any]] = []
        for doc_id in raw_hits:
            ref_mh = lsh_index.minhashes.get(doc_id)
            est_sim = float(query_mh.jaccard(ref_mh)) if ref_mh is not None else 0.0
            if est_sim < min_similarity:
                continue
            item: dict[str, Any] = {
                "doc_id": doc_id,
                "estimated_jaccard": round(est_sim, 6),
                "lsh_threshold": lsh_index.threshold,
                "num_perm": lsh_index.num_perm,
            }
            if include_exact_jaccard and doc_id in lsh_index.shingles:
                item["exact_jaccard"] = round(
                    exact_jaccard(q_shingles, lsh_index.shingles[doc_id]), 6
                )
            results.append(item)
        results.sort(key=lambda r: (-r["estimated_jaccard"], r["doc_id"]))
    elif isinstance(lsh_index, MinHashLSH):
        q_shingles = (
            query_shingles
            if query_shingles is not None
            else generate_shingles(
                text,
                k=k,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
            )
        )
        if not q_shingles:
            return []
        num_perm = int(getattr(lsh_index, "h", 128))
        query_mh = generate_minhash_from_shingles(q_shingles, num_perm=num_perm)
        raw_hits = list(dict.fromkeys(str(doc_id) for doc_id in lsh_index.query(query_mh)))
        results = [
            {
                "doc_id": doc_id,
                "estimated_jaccard": None,
                "lsh_threshold": None,
                "num_perm": num_perm,
            }
            for doc_id in sorted(raw_hits)
        ]
    else:
        raise TypeError(f"Unsupported lsh_index type: {type(lsh_index)!r}")

    if top_k is not None:
        results = results[:top_k]
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    return results


def load_module1_reference_corpus(
    project_root: Path | str | None = None,
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    use_normalized: bool = True,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Load unique Module 1 PAN-PC-11 reference passages and paired evaluation rows.

    Uses `pair_id` as the unique passage reference identifier (`ref_<pair_id>`) so
    every ground-truth positive query in `plagiarism_test.csv` maps unambiguously
    to its corresponding source passage while preserving `source_doc_id`.
    """
    root = Path(project_root) if project_root is not None else Path.cwd()
    frames: list[pd.DataFrame] = []
    for sp in splits:
        if sp in ("train", "val"):
            p = root / "datasets" / "processed" / f"plagiarism_{sp}.csv"
        elif sp == "test":
            p = root / "datasets" / "test" / "plagiarism_test.csv"
        else:
            raise ValueError(f"Unknown split: {sp}")
        if not p.exists():
            raise FileNotFoundError(f"Module 1 split not found: {p}")
        frames.append(pd.read_csv(p))

    df = pd.concat(frames, ignore_index=True)
    text_col = "text_a_norm" if use_normalized else "text_a"
    ref_docs = {
        str(row.pair_id): str(getattr(row, text_col))
        for row in df.itertuples(index=False)
    }
    return ref_docs, df


def _eval_binary_retrieval(
    predicted_sets: list[set[str]],
    ground_truth_sets: list[set[str]],
) -> tuple[float, float, float]:
    """Micro-averaged precision, recall, and F1 across per-query retrieved sets."""
    tp = sum(len(pred & gt) for pred, gt in zip(predicted_sets, ground_truth_sets))
    fp = sum(len(pred - gt) for pred, gt in zip(predicted_sets, ground_truth_sets))
    fn = sum(len(gt - pred) for pred, gt in zip(predicted_sets, ground_truth_sets))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def benchmark_retrieval_approaches(
    reference_documents: Mapping[str, str] | Iterable[tuple[str, str]] | pd.DataFrame,
    queries: Iterable[tuple[str, str]],
    relevant_doc_ids: Mapping[str, set[str] | str] | None = None,
    *,
    threshold: float = 0.25,
    num_perm: int = 128,
    k: int = 2,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> pd.DataFrame:
    """Benchmark Brute-Force Jaccard, MinHash (no LSH), and MinHash + LSH on identical inputs.

    Measures index construction time, query runtime, average candidates evaluated,
    candidate reduction percentage, agreement with exact Jaccard >= threshold,
    and recall of known relevant (plagiarized) reference documents.
    """
    ref_list = _coerce_reference_documents(reference_documents)
    ref_ids = [doc_id for doc_id, _ in ref_list]
    n_ref = len(ref_list)
    query_list = [(str(qid), "" if qtxt is None else str(qtxt)) for qid, qtxt in queries]
    n_queries = len(query_list)

    # Normalize relevant_doc_ids mapping
    rel_map: dict[str, set[str]] = {}
    if relevant_doc_ids is not None:
        for qid, target in relevant_doc_ids.items():
            if isinstance(target, (set, list, tuple)):
                rel_map[str(qid)] = {str(t) for t in target}
            elif target is not None and not (isinstance(target, float) and np.isnan(target)):
                rel_map[str(qid)] = {str(target)}

    # Pre-tokenize query shingles once per approach inside its timing window where appropriate
    # 1. Brute-force exact k-shingle Jaccard
    t0 = time.perf_counter()
    ref_shingles: dict[str, set[str]] = {
        doc_id: generate_shingles(
            txt, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
        )
        for doc_id, txt in ref_list
    }
    bf_index_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    bf_hits: list[set[str]] = []
    for _, qtxt in query_list:
        qsh = generate_shingles(
            qtxt, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
        )
        hits = {
            doc_id
            for doc_id, rsh in ref_shingles.items()
            if exact_jaccard(qsh, rsh) >= threshold
        }
        bf_hits.append(hits)
    bf_query_time = time.perf_counter() - t1

    # 2. MinHash without LSH (linear scan over all reference MinHashes)
    t0 = time.perf_counter()
    ref_minhashes: dict[str, MinHash] = {}
    for doc_id, txt in ref_list:
        sh = generate_shingles(
            txt, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
        )
        ref_minhashes[doc_id] = generate_minhash_from_shingles(sh, num_perm=num_perm)
    mh_index_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    mh_hits: list[set[str]] = []
    for _, qtxt in query_list:
        qmh = generate_minhash(
            qtxt,
            num_perm=num_perm,
            k=k,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
        hits = {
            doc_id
            for doc_id, rmh in ref_minhashes.items()
            if qmh.jaccard(rmh) >= threshold
        }
        mh_hits.append(hits)
    mh_query_time = time.perf_counter() - t1

    # 3. MinHash with LSH (bucket retrieval + MinHash similarity scoring)
    bundle = build_lsh_index(
        ref_list,
        threshold=threshold,
        num_perm=num_perm,
        k=k,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        store_shingles=False,
    )
    lsh_index_time = bundle.build_time_sec

    t1 = time.perf_counter()
    lsh_raw_buckets: list[set[str]] = []
    lsh_scored_hits: list[set[str]] = []
    for _, qtxt in query_list:
        qmh = generate_minhash(
            qtxt,
            num_perm=num_perm,
            k=k,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
        bucket_ids = {str(doc_id) for doc_id in bundle.lsh.query(qmh)}
        lsh_raw_buckets.append(bucket_ids)
        scored = {
            doc_id
            for doc_id in bucket_ids
            if qmh.jaccard(bundle.minhashes[doc_id]) >= threshold
        }
        lsh_scored_hits.append(scored)
    lsh_query_time = time.perf_counter() - t1

    def _known_recall(pred_sets: list[set[str]]) -> float | None:
        if not rel_map:
            return None
        total_rel = 0
        found_rel = 0
        for (qid, _), preds in zip(query_list, pred_sets):
            gt = rel_map.get(qid)
            if gt:
                total_rel += len(gt)
                found_rel += len(preds & gt)
        return round(found_rel / total_rel, 4) if total_rel > 0 else 0.0

    rows = []
    for method, idx_t, qry_t, eval_cnts, pred_sets, raw_sets in [
        (
            "Brute-Force Exact Jaccard",
            bf_index_time,
            bf_query_time,
            [n_ref] * n_queries,
            bf_hits,
            bf_hits,
        ),
        (
            "MinHash (Linear Scan)",
            mh_index_time,
            mh_query_time,
            [n_ref] * n_queries,
            mh_hits,
            mh_hits,
        ),
        (
            "MinHash + LSH (Bucket Retrieval)",
            lsh_index_time,
            lsh_query_time,
            [len(b) for b in lsh_raw_buckets],
            lsh_raw_buckets,
            lsh_raw_buckets,
        ),
        (
            "MinHash + LSH (Filtered >= Threshold)",
            lsh_index_time,
            lsh_query_time,
            [len(b) for b in lsh_raw_buckets],
            lsh_scored_hits,
            lsh_raw_buckets,
        ),
    ]:
        avg_eval = float(np.mean(eval_cnts)) if eval_cnts else 0.0
        avg_returned = float(np.mean([len(s) for s in pred_sets])) if pred_sets else 0.0
        reduction_pct = 100.0 * (1.0 - (avg_eval / n_ref)) if n_ref > 0 else 0.0
        prec_ex, rec_ex, f1_ex = _eval_binary_retrieval(pred_sets, bf_hits)
        rows.append(
            {
                "approach": method,
                "num_reference_docs": n_ref,
                "num_queries": n_queries,
                "threshold": threshold,
                "num_perm": num_perm,
                "k": k,
                "index_time_sec": round(idx_t, 4),
                "query_time_sec": round(qry_t, 4),
                "total_time_sec": round(idx_t + qry_t, 4),
                "ms_per_query": round((qry_t / max(n_queries, 1)) * 1000.0, 3),
                "avg_candidates_evaluated": round(avg_eval, 2),
                "avg_candidates_returned": round(avg_returned, 2),
                "candidate_reduction_pct": round(reduction_pct, 2),
                "precision_vs_exact": round(prec_ex, 4),
                "recall_vs_exact": round(rec_ex, 4),
                "f1_vs_exact": round(f1_ex, 4),
                "known_similar_recall": _known_recall(pred_sets),
            }
        )

    return pd.DataFrame(rows)


def sweep_lsh_thresholds(
    reference_documents: Mapping[str, str] | Iterable[tuple[str, str]] | pd.DataFrame,
    queries: Iterable[tuple[str, str]],
    relevant_doc_ids: Mapping[str, set[str] | str],
    *,
    thresholds: Iterable[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
    num_perm: int = 128,
    k: int = 2,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> pd.DataFrame:
    """Measure the effect of LSH threshold on runtime, candidate reduction, and recall."""
    ref_list = _coerce_reference_documents(reference_documents)
    n_ref = len(ref_list)
    query_list = [(str(qid), "" if qtxt is None else str(qtxt)) for qid, qtxt in queries]

    rel_map: dict[str, set[str]] = {}
    for qid, target in relevant_doc_ids.items():
        if isinstance(target, (set, list, tuple)):
            rel_map[str(qid)] = {str(t) for t in target}
        elif target is not None and not (isinstance(target, float) and np.isnan(target)):
            rel_map[str(qid)] = {str(target)}

    # Precompute reference and query MinHashes once across thresholds
    ref_mhs = [
        (
            doc_id,
            generate_minhash(
                txt, num_perm=num_perm, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
            ),
        )
        for doc_id, txt in ref_list
    ]
    query_mhs = [
        (
            qid,
            generate_minhash(
                qtxt, num_perm=num_perm, k=k, lowercase=lowercase, strip_punctuation=strip_punctuation
            ),
        )
        for qid, qtxt in query_list
    ]

    records: list[dict[str, Any]] = []
    for thr in thresholds:
        t0 = time.perf_counter()
        lsh = MinHashLSH(threshold=float(thr), num_perm=num_perm)
        for doc_id, mh in ref_mhs:
            lsh.insert(doc_id, mh)
        build_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        cand_counts: list[int] = []
        total_rel = 0
        found_rel = 0
        for qid, qmh in query_mhs:
            hits = {str(d) for d in lsh.query(qmh)}
            cand_counts.append(len(hits))
            gt = rel_map.get(qid)
            if gt:
                total_rel += len(gt)
                found_rel += len(hits & gt)
        query_t = time.perf_counter() - t1

        avg_cands = float(np.mean(cand_counts)) if cand_counts else 0.0
        red_pct = 100.0 * (1.0 - (avg_cands / n_ref)) if n_ref > 0 else 0.0
        recall = found_rel / total_rel if total_rel > 0 else 0.0
        records.append(
            {
                "threshold": float(thr),
                "num_perm": num_perm,
                "k": k,
                "build_time_sec": round(build_t, 4),
                "query_time_sec": round(query_t, 4),
                "avg_candidates": round(avg_cands, 2),
                "candidate_reduction_pct": round(red_pct, 2),
                "known_similar_recall": round(recall, 4),
            }
        )

    return pd.DataFrame(records)
