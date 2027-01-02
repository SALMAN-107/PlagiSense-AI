"""Reproducible sentence-level dataset preparation pipeline for PlagiSense AI.

Transforms existing pair datasets (PAN-PC-11, MRPC, and optionally Webis-CPC-11) into a
traceable, deduplicated, leak-free **sentence-level** dataset aligned with the actual
prediction unit of `app.py` and `src/integration.py` (`src.preprocessing.split_sentences`).

Design invariants:
1. Never invent ground-truth labels. Ambiguous or unaligned pairs are recorded in an
   excluded/review table rather than forced into a target category.
2. Never overwrite existing files in `datasets/processed/` or `datasets/test/`.
   Outputs always write to a separate directory (default: `datasets/sentence_level/`).
3. Preserve original labels (`original_label`, `original_label_name`, `original_fine_label`,
   `original_task_type`, `dataset_source`, `obfuscation`), text (`text_a`, `text_b`),
   and provenance (`source_doc_id`, `candidate_doc_id`, offsets, `parent_pair_id`,
   `parent_group_id`, sentence indices, alignment scores).
4. Never mislabel paraphrase-identification corpora (MRPC / Webis-CPC-11) as plagiarism.
5. Prevent document-level, source-level, parent-group, and text-level leakage via
   connected-component grouping before stratified multi-class train/val/test splitting.
6. Detect unresolved Git LFS pointer files explicitly instead of mis-parsing them as CSV.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.dataset_pipeline import normalize_text, text_sha1
from src.preprocessing import split_sentences

DATASET_PIPELINE_VERSION = "1.0.0"

TARGET_CATEGORIES: tuple[str, ...] = (
    "exact_plagiarism",
    "light_paraphrasing",
    "moderate_paraphrasing",
    "heavy_paraphrasing",
    "original_writing",
    "semantically_related_independent",
)

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

EXPECTED_SOURCE_FILES: dict[str, str] = {
    "plagiarism_train": "processed/plagiarism_train.csv",
    "plagiarism_val": "processed/plagiarism_val.csv",
    "plagiarism_test": "test/plagiarism_test.csv",
    "mrpc_train": "processed/mrpc_train.csv",
    "mrpc_val": "processed/mrpc_val.csv",
    "mrpc_test": "test/mrpc_test.csv",
    "webis_cpc11_train": "processed/webis_cpc11_train.csv",
    "webis_cpc11_val": "processed/webis_cpc11_val.csv",
    "webis_cpc11_test": "test/webis_cpc11_test.csv",
    "paraphrase_train": "processed/paraphrase_train.csv",
    "paraphrase_val": "processed/paraphrase_val.csv",
    "paraphrase_test": "test/paraphrase_test.csv",
}

SENTENCE_DATASET_COLUMNS: list[str] = [
    "sentence_pair_id",
    "parent_pair_id",
    "parent_group_id",
    "dataset_source",
    "original_task_type",
    "original_split",
    "original_label",
    "original_label_name",
    "original_fine_label",
    "obfuscation",
    "category",
    "is_plagiarism",
    "label_origin",
    "review_required",
    "text_a",
    "text_b",
    "text_a_norm",
    "text_b_norm",
    "source_doc_id",
    "candidate_doc_id",
    "parent_source_offset",
    "parent_suspicious_offset",
    "source_sentence_index",
    "candidate_sentence_index",
    "alignment_method",
    "alignment_score",
    "len_a_chars",
    "len_b_chars",
    "len_a_words",
    "len_b_words",
    "length_ratio",
    "group_id",
    "split",
    "dataset_version",
]

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

# Minimum alignment confidence required before keeping an extracted sentence pair
# from a multi-sentence passage. Pairs below these cutoffs are logged as unaligned
# in the excluded/review table rather than forced into a noisy label.
DEFAULT_ALIGNMENT_THRESHOLDS: dict[str, float] = {
    "exact_plagiarism": 0.90,
    "light_paraphrasing": 0.35,
    "moderate_paraphrasing": 0.22,
    "heavy_paraphrasing": 0.15,
}

SemanticSimFn = Callable[[Sequence[str], Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class SentenceDatasetConfig:
    """Configuration controlling sentence extraction, filtering, and splitting."""

    datasets_dir: str = "datasets"
    output_dir: str = "datasets/sentence_level"
    include_paraphrase_corpora: bool = False
    include_webis_accepted: bool = False
    min_chars: int = 20
    min_words: int = 4
    max_words_per_sentence: int = 120
    max_sentences_per_passage: int = 5
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    exact_alignment_min: float = DEFAULT_ALIGNMENT_THRESHOLDS["exact_plagiarism"]
    light_alignment_min: float = DEFAULT_ALIGNMENT_THRESHOLDS["light_paraphrasing"]
    moderate_alignment_min: float = DEFAULT_ALIGNMENT_THRESHOLDS["moderate_paraphrasing"]
    heavy_alignment_min: float = DEFAULT_ALIGNMENT_THRESHOLDS["heavy_paraphrasing"]

    def __post_init__(self) -> None:
        if not np.isclose(self.train_ratio + self.val_ratio + self.test_ratio, 1.0, atol=1e-6):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
        if self.min_chars < 1 or self.min_words < 1:
            raise ValueError("min_chars and min_words must be >= 1.")
        if self.max_sentences_per_passage < 1:
            raise ValueError("max_sentences_per_passage must be >= 1.")

    def threshold_for(self, category: str) -> float:
        mapping = {
            "exact_plagiarism": self.exact_alignment_min,
            "light_paraphrasing": self.light_alignment_min,
            "moderate_paraphrasing": self.moderate_alignment_min,
            "heavy_paraphrasing": self.heavy_alignment_min,
        }
        return mapping.get(category, 0.0)


def parse_lfs_pointer(path: Path | str) -> dict[str, Any] | None:
    """Return parsed Git LFS metadata if `path` is a pointer file, else `None`."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    with p.open("rb") as fh:
        header = fh.read(512)
    if not header.startswith(LFS_POINTER_PREFIX):
        return None
    info: dict[str, Any] = {"is_lfs_pointer": True}
    for line in header.decode("utf-8", errors="replace").splitlines():
        if line.startswith("oid sha256:"):
            info["oid_sha256"] = line.split("oid sha256:", 1)[1].strip()
        elif line.startswith("size "):
            raw_size = line.split("size ", 1)[1].strip()
            info["expected_bytes"] = int(raw_size) if raw_size.isdigit() else raw_size
    return info


def compute_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file for dataset version provenance."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_verified_csv(path: Path | str) -> pd.DataFrame:
    """Load a CSV only after verifying it exists and is not an unresolved Git LFS pointer."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {p}. Run `git lfs install && git lfs pull` "
            "or regenerate datasets via `src/dataset_pipeline.py`."
        )
    lfs_info = parse_lfs_pointer(p)
    if lfs_info is not None:
        oid = lfs_info.get("oid_sha256", "unknown")
        expected = lfs_info.get("expected_bytes", "unknown")
        raise FileNotFoundError(
            f"{p} is an unresolved Git LFS pointer (sha256={oid}, expected_bytes={expected}), "
            "not actual CSV data. From the repository root run: "
            "git lfs install && git lfs pull"
        )
    return pd.read_csv(p)


def inspect_existing_datasets(datasets_dir: Path | str = "datasets") -> dict[str, Any]:
    """Inspect all expected source dataset CSVs without modifying them."""
    root = Path(datasets_dir)
    files_report: dict[str, Any] = {}
    ready_count = 0
    lfs_count = 0
    missing_count = 0

    for name, rel_path in EXPECTED_SOURCE_FILES.items():
        full_path = root / rel_path
        if not full_path.exists():
            missing_count += 1
            files_report[name] = {
                "path": str(rel_path).replace("\\", "/"),
                "status": "missing",
            }
            continue
        lfs_info = parse_lfs_pointer(full_path)
        if lfs_info is not None:
            lfs_count += 1
            files_report[name] = {
                "path": str(rel_path).replace("\\", "/"),
                "status": "lfs_pointer",
                "disk_bytes": int(full_path.stat().st_size),
                "expected_bytes": lfs_info.get("expected_bytes"),
                "oid_sha256": lfs_info.get("oid_sha256"),
            }
            continue
        df = pd.read_csv(full_path)
        ready_count += 1
        files_report[name] = {
            "path": str(rel_path).replace("\\", "/"),
            "status": "ready",
            "disk_bytes": int(full_path.stat().st_size),
            "sha256": compute_file_sha256(full_path),
            "rows": int(len(df)),
            "columns": list(df.columns),
            "fine_labels": (
                df["fine_label"].value_counts(dropna=False).to_dict()
                if "fine_label" in df.columns
                else {}
            ),
        }

    return {
        "datasets_dir": str(root).replace("\\", "/"),
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_expected": len(EXPECTED_SOURCE_FILES),
            "ready": ready_count,
            "lfs_pointers": lfs_count,
            "missing": missing_count,
        },
        "files": files_report,
    }


def map_source_to_category(
    dataset_source: str,
    label: int,
    fine_label: str,
    *,
    include_paraphrase_corpora: bool = False,
    include_webis_accepted: bool = False,
) -> dict[str, Any]:
    """Map an original dataset annotation to one of the 6 target categories or exclude.

    Strict rule: Never invent labels. Ambiguous classes (such as Webis-CPC-11 rejected
    attempts, which mix spam and verbatim copies) return `category=None` with an explicit
    `exclusion_reason` so they are audited instead of forced into a misleading label.
    """
    src = str(dataset_source).strip().lower()
    fine = str(fine_label).strip().lower()
    lbl = int(label)

    # 1. PAN-PC-11 (external plagiarism corpus — verified plagiarism annotations)
    if src == "pan_pc_11":
        if lbl == 1 and fine == "artificial_none":
            return {
                "category": "exact_plagiarism",
                "is_plagiarism": 1,
                "label_origin": "direct_source_annotation",
                "review_required": False,
                "exclusion_reason": None,
            }
        if lbl == 1 and fine == "artificial_low":
            return {
                "category": "light_paraphrasing",
                "is_plagiarism": 1,
                "label_origin": "direct_source_annotation",
                "review_required": False,
                "exclusion_reason": None,
            }
        if lbl == 1 and fine == "simulated":
            return {
                "category": "moderate_paraphrasing",
                "is_plagiarism": 1,
                "label_origin": "direct_source_annotation_tier_mapped",
                "review_required": True,
                "exclusion_reason": None,
            }
        if lbl == 1 and fine == "artificial_high":
            return {
                "category": "heavy_paraphrasing",
                "is_plagiarism": 1,
                "label_origin": "direct_source_annotation",
                "review_required": False,
                "exclusion_reason": None,
            }
        if lbl == 0 and fine in {"negative_clean_doc", "negative_nonoverlap_span"}:
            return {
                "category": "original_writing",
                "is_plagiarism": 0,
                "label_origin": "direct_source_annotation",
                "review_required": False,
                "exclusion_reason": None,
            }
        return {
            "category": None,
            "is_plagiarism": None,
            "label_origin": "unmapped_pan_label",
            "review_required": True,
            "exclusion_reason": f"unmapped_pan_fine_label:{fine}",
        }

    # 2. MRPC (native sentence-level paraphrase corpus — NEVER labeled as plagiarism)
    if src == "mrpc":
        if lbl == 0 or fine == "mrpc_non_paraphrase":
            return {
                "category": "semantically_related_independent",
                "is_plagiarism": 0,
                "label_origin": "direct_source_annotation",
                "review_required": False,
                "exclusion_reason": None,
            }
        if lbl == 1 or fine == "mrpc_paraphrase":
            if include_paraphrase_corpora:
                return {
                    "category": "moderate_paraphrasing",
                    "is_plagiarism": 0,
                    "label_origin": "paraphrase_corpus_not_plagiarism",
                    "review_required": True,
                    "exclusion_reason": None,
                }
            return {
                "category": None,
                "is_plagiarism": 0,
                "label_origin": "excluded_by_policy_no_tier",
                "review_required": False,
                "exclusion_reason": "mrpc_paraphrase_no_severity_tier",
            }

    # 3. Webis-CPC-11 (paragraph-level crowdsourced paraphrases — NEVER plagiarism)
    if src == "webis_cpc_11":
        if lbl == 0 or fine == "rejected_paraphrase":
            return {
                "category": None,
                "is_plagiarism": 0,
                "label_origin": "ambiguous_source_label",
                "review_required": True,
                "exclusion_reason": "ambiguous_rejected_paraphrase",
            }
        if lbl == 1 or fine == "accepted_paraphrase":
            if include_webis_accepted and include_paraphrase_corpora:
                return {
                    "category": "moderate_paraphrasing",
                    "is_plagiarism": 0,
                    "label_origin": "paraphrase_corpus_not_plagiarism",
                    "review_required": True,
                    "exclusion_reason": None,
                }
            return {
                "category": None,
                "is_plagiarism": 0,
                "label_origin": "excluded_by_policy_no_tier",
                "review_required": False,
                "exclusion_reason": "webis_paraphrase_no_severity_tier",
            }

    return {
        "category": None,
        "is_plagiarism": None,
        "label_origin": "unknown_source",
        "review_required": True,
        "exclusion_reason": f"unknown_source_or_label:{src}:{lbl}:{fine}",
    }


def _word_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _char_ngram_set(text: str, n: int = 4) -> set[str]:
    low = text.lower()
    if len(low) < n:
        return {low} if low else set()
    return {low[i : i + n] for i in range(len(low) - n + 1)}


def _jaccard_sets(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = sum(1 for item in a if item in b)
    if inter == 0:
        return 0.0
    return float(inter / (len(a) + len(b) - inter))


def _lexical_alignment_score(sent_a: str, sent_b: str) -> tuple[float, str]:
    """Compute conservative lexical alignment confidence for sentence-pair extraction."""
    na = normalize_text(sent_a).casefold()
    nb = normalize_text(sent_b).casefold()
    if not na or not nb:
        return 0.0, "empty"
    if na == nb:
        return 1.0, "exact_normalized_match"
    word_sim = _jaccard_sets(_word_set(na), _word_set(nb))
    char_sim = _jaccard_sets(_char_ngram_set(na, 4), _char_ngram_set(nb, 4))
    score = 0.55 * word_sim + 0.45 * char_sim
    return round(float(score), 6), "lexical_mutual_best"


def _filter_valid_sentences(
    sentences: Sequence[str],
    *,
    min_chars: int,
    min_words: int,
    max_words_per_sentence: int,
) -> list[tuple[int, str]]:
    """Keep `(orig_index, text)` for sentences satisfying length quality bounds."""
    valid: list[tuple[int, str]] = []
    for idx, sent in enumerate(sentences):
        norm = normalize_text(sent)
        wcount = len(norm.split())
        if len(norm) >= min_chars and min_words <= wcount <= max_words_per_sentence:
            valid.append((idx, sent.strip()))
    return valid


def align_sentences_between_passages(
    text_a: str,
    text_b: str,
    *,
    category: str,
    config: SentenceDatasetConfig,
    semantic_sim_fn: SemanticSimFn | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Extract aligned sentence pairs from two passages without inventing false pairs.

    Returns `(kept_matches, dropped_unaligned_count)`.
    """
    raw_sents_a = split_sentences(str(text_a))
    raw_sents_b = split_sentences(str(text_b))
    sents_a = _filter_valid_sentences(
        raw_sents_a,
        min_chars=config.min_chars,
        min_words=config.min_words,
        max_words_per_sentence=config.max_words_per_sentence,
    )
    sents_b = _filter_valid_sentences(
        raw_sents_b,
        min_chars=config.min_chars,
        min_words=config.min_words,
        max_words_per_sentence=config.max_words_per_sentence,
    )
    if not sents_a or not sents_b:
        return [], max(len(raw_sents_a), len(raw_sents_b))

    # Native single-sentence pair (e.g., MRPC or already segmented sentence)
    if len(raw_sents_a) == 1 and len(raw_sents_b) == 1:
        score, method = _lexical_alignment_score(sents_a[0][1], sents_b[0][1])
        return (
            [
                {
                    "text_a": sents_a[0][1],
                    "text_b": sents_b[0][1],
                    "source_sentence_index": sents_a[0][0],
                    "candidate_sentence_index": sents_b[0][0],
                    "alignment_method": "native_sentence_pair",
                    "alignment_score": 1.0 if method == "exact_normalized_match" else score,
                }
            ],
            0,
        )

    # Verified non-plagiarized negative passage pair -> sample distinct sentences deterministically
    if category == "original_writing":
        n_pairs = min(len(sents_a), len(sents_b), config.max_sentences_per_passage)
        rng = np.random.default_rng(
            int(hashlib.sha1(f"{text_a[:64]}|{text_b[:64]}".encode("utf-8", "replace")).hexdigest()[:8], 16)
        )
        idx_a = sorted(rng.choice(len(sents_a), size=n_pairs, replace=False).tolist())
        idx_b = list(rng.choice(len(sents_b), size=n_pairs, replace=False).tolist())
        matches: list[dict[str, Any]] = []
        for ia, ib in zip(idx_a, idx_b):
            sa_idx, sa_txt = sents_a[ia]
            sb_idx, sb_txt = sents_b[ib]
            # Never keep accidentally identical boilerplate inside original_writing negatives
            if normalize_text(sa_txt).casefold() == normalize_text(sb_txt).casefold():
                continue
            lex_score, _ = _lexical_alignment_score(sa_txt, sb_txt)
            matches.append(
                {
                    "text_a": sa_txt,
                    "text_b": sb_txt,
                    "source_sentence_index": sa_idx,
                    "candidate_sentence_index": sb_idx,
                    "alignment_method": "independent_negative_sample",
                    "alignment_score": lex_score,
                }
            )
        return matches, max(0, max(len(sents_a), len(sents_b)) - len(matches))

    # Multi-sentence positive passage -> mutual best-match alignment with strict floor
    n_a, n_b = len(sents_a), len(sents_b)
    scores = np.zeros((n_a, n_b), dtype=np.float32)
    methods: list[list[str]] = [[""] * n_b for _ in range(n_a)]

    for i, (_, sa) in enumerate(sents_a):
        for j, (_, sb) in enumerate(sents_b):
            sc, mth = _lexical_alignment_score(sa, sb)
            scores[i, j] = sc
            methods[i][j] = mth

    # Optional semantic reinforcement for heavy/moderate paraphrasing
    if semantic_sim_fn is not None and category in {"moderate_paraphrasing", "heavy_paraphrasing"}:
        flat_a: list[str] = []
        flat_b: list[str] = []
        coords: list[tuple[int, int]] = []
        for i, (_, sa) in enumerate(sents_a):
            for j, (_, sb) in enumerate(sents_b):
                if methods[i][j] != "exact_normalized_match":
                    flat_a.append(sa)
                    flat_b.append(sb)
                    coords.append((i, j))
        if coords:
            sem_vals = np.asarray(semantic_sim_fn(flat_a, flat_b), dtype=np.float32)
            for (i, j), sem_v in zip(coords, sem_vals):
                combined = float(max(scores[i, j], sem_v))
                if sem_v > scores[i, j]:
                    methods[i][j] = "semantic_mutual_best"
                scores[i, j] = round(combined, 6)

    min_score = config.threshold_for(category)
    best_b_for_a = np.argmax(scores, axis=1)
    best_a_for_b = np.argmax(scores, axis=0)

    candidates: list[dict[str, Any]] = []
    for i in range(n_a):
        j = int(best_b_for_a[i])
        if int(best_a_for_b[j]) != i:
            continue  # Require mutual best match to prevent one-to-many hallucinated links
        val = float(scores[i, j])
        if val < min_score:
            continue
        candidates.append(
            {
                "text_a": sents_a[i][1],
                "text_b": sents_b[j][1],
                "source_sentence_index": sents_a[i][0],
                "candidate_sentence_index": sents_b[j][0],
                "alignment_method": methods[i][j],
                "alignment_score": round(val, 6),
            }
        )

    candidates.sort(key=lambda item: (-item["alignment_score"], item["source_sentence_index"]))
    kept = candidates[: config.max_sentences_per_passage]
    dropped = max(0, max(n_a, n_b) - len(kept))
    return kept, dropped


def deduplicate_sentence_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact normalized duplicates, symmetric duplicates, and label conflicts."""
    audit: dict[str, int] = {"before_dedup": int(len(df))}
    if df.empty:
        audit.update(
            {
                "conflicting_label_rows_removed": 0,
                "exact_duplicates_removed": 0,
                "symmetric_duplicates_removed": 0,
                "after_dedup": 0,
            }
        )
        return df.copy(), audit

    out = df.copy()
    hash_a = out["text_a_norm"].map(text_sha1)
    hash_b = out["text_b_norm"].map(text_sha1)
    out["_pair_hash"] = hash_a + "_" + hash_b
    out["_sym_hash"] = [
        f"{min(ha, hb)}_{max(ha, hb)}" for ha, hb in zip(hash_a, hash_b)
    ]

    # Drop any identical (symmetric) sentence pairs assigned conflicting categories
    cat_nunique = out.groupby("_sym_hash")["category"].transform("nunique")
    conflict_mask = cat_nunique > 1
    audit["conflicting_label_rows_removed"] = int(conflict_mask.sum())
    out = out.loc[~conflict_mask].copy()

    # Exact directed duplicate removal
    exact_dup = out.duplicated(subset=["_pair_hash"], keep="first")
    audit["exact_duplicates_removed"] = int(exact_dup.sum())
    out = out.loc[~exact_dup].copy()

    # Symmetric reversed duplicate removal
    sym_dup = out.duplicated(subset=["_sym_hash"], keep="first")
    audit["symmetric_duplicates_removed"] = int(sym_dup.sum())
    out = out.loc[~sym_dup].copy()

    out = out.drop(columns=["_pair_hash", "_sym_hash"]).reset_index(drop=True)
    audit["after_dedup"] = int(len(out))
    return out, audit


def assign_source_groups(
    df: pd.DataFrame,
    group_prefix: str = "sent",
) -> pd.DataFrame:
    """Assign connected-component group IDs keeping source, doc, parent, and text together."""
    out = df.copy().reset_index(drop=True)
    n = len(out)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen: dict[str, int] = {}

    def link(key: str, idx: int) -> None:
        if not key:
            return
        if key in seen:
            union(seen[key], idx)
        else:
            seen[key] = idx

    for idx, row in enumerate(out.itertuples(index=False)):
        for attr, prefix in (
            ("source_doc_id", "sdoc"),
            ("candidate_doc_id", "cdoc"),
            ("parent_pair_id", "ppair"),
            ("parent_group_id", "pgrp"),
        ):
            val = getattr(row, attr, "")
            if val is not None and str(val).strip() and str(val) != "nan":
                link(f"{prefix}:{val}", idx)
        # Treat both source and candidate doc IDs in the same ID space too
        for attr in ("source_doc_id", "candidate_doc_id"):
            val = getattr(row, attr, "")
            if val is not None and str(val).strip() and str(val) != "nan":
                link(f"anydoc:{val}", idx)
        link(f"txt:{text_sha1(str(row.text_a_norm))}", idx)
        link(f"txt:{text_sha1(str(row.text_b_norm))}", idx)

    root_to_gid: dict[int, str] = {}
    group_ids: list[str] = []
    counter = 0
    for idx in range(n):
        r = find(idx)
        if r not in root_to_gid:
            root_to_gid[r] = f"{group_prefix}_g{counter:05d}"
            counter += 1
        group_ids.append(root_to_gid[r])

    out["group_id"] = group_ids
    return out


def split_sentence_dataset_stratified(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign connected-component groups to train/val/test balancing all target categories."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")
    out = df.copy()
    if out.empty:
        out["split"] = pd.Series(dtype=str)
        return out

    rng = np.random.default_rng(random_state)
    total_n = len(out)
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    targets = {sp: total_n * r for sp, r in ratios.items()}
    categories = sorted(out["category"].unique().tolist())
    cat_totals = out["category"].value_counts().to_dict()
    cat_targets = {
        sp: {cat: cat_totals[cat] * ratios[sp] for cat in categories}
        for sp in ("train", "val", "test")
    }

    # Summarize each connected component by size and category histogram
    grp_records: list[dict[str, Any]] = []
    for gid, grp in out.groupby("group_id"):
        grp_records.append(
            {
                "group_id": str(gid),
                "size": int(len(grp)),
                "cat_counts": Counter(grp["category"]),
                "tie": float(rng.random()),
            }
        )
    grp_records.sort(key=lambda r: (-r["size"], r["tie"]))

    counts = {"train": 0, "val": 0, "test": 0}
    cat_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    group_to_split: dict[str, str] = {}

    for rec in grp_records:
        g_size = rec["size"]
        g_cats: Counter[str] = rec["cat_counts"]

        best_split = "train"
        best_score = -1e18
        for sp in ("train", "val", "test"):
            size_deficit = (targets[sp] - counts[sp]) / max(targets[sp], 1.0)
            cat_gain = 0.0
            for cat, cnt in g_cats.items():
                ct = max(cat_targets[sp][cat], 1.0)
                cat_gain += ((cat_targets[sp][cat] - cat_counts[sp][cat]) / ct) * (cnt / max(g_size, 1))
            overflow_pen = max(
                0.0,
                (counts[sp] + g_size - targets[sp] * 1.15) / max(targets[sp], 1.0),
            )
            score = 0.45 * size_deficit + 0.55 * cat_gain - 2.0 * overflow_pen
            if score > best_score:
                best_score = score
                best_split = sp

        group_to_split[rec["group_id"]] = best_split
        counts[best_split] += g_size
        cat_counts[best_split].update(g_cats)

    out["split"] = out["group_id"].map(group_to_split)
    return out


def verify_sentence_dataset_leakage(df: pd.DataFrame) -> dict[str, int]:
    """Exhaustively check zero cross-split leakage across groups, docs, parents, and texts."""
    splits = ("train", "val", "test")
    report: dict[str, int] = {}

    def _cross_overlap(sets: dict[str, set[str]]) -> int:
        return (
            len(sets["train"] & sets["val"])
            + len(sets["train"] & sets["test"])
            + len(sets["val"] & sets["test"])
        )

    for col in ("group_id", "parent_pair_id", "parent_group_id", "text_a_norm", "text_b_norm"):
        if col not in df.columns:
            continue
        sets = {
            sp: {
                str(v)
                for v in df.loc[df["split"] == sp, col].dropna()
                if str(v).strip() and str(v) != "nan"
            }
            for sp in splits
        }
        report[f"{col}_cross_split_overlap"] = _cross_overlap(sets)

    doc_sets: dict[str, set[str]] = {}
    for sp in splits:
        sub = df.loc[df["split"] == sp]
        vals = set(sub["source_doc_id"].dropna().astype(str)) | set(
            sub["candidate_doc_id"].dropna().astype(str)
        )
        doc_sets[sp] = {v for v in vals if v.strip() and v != "nan"}
    report["doc_id_cross_split_overlap"] = _cross_overlap(doc_sets)

    # Directed and symmetric exact sentence-pair overlap
    dir_sets: dict[str, set[str]] = {}
    sym_sets: dict[str, set[str]] = {}
    for sp in splits:
        sub = df.loc[df["split"] == sp]
        ha = sub["text_a_norm"].map(text_sha1)
        hb = sub["text_b_norm"].map(text_sha1)
        dir_sets[sp] = {f"{a}_{b}" for a, b in zip(ha, hb)}
        sym_sets[sp] = {f"{min(a, b)}_{max(a, b)}" for a, b in zip(ha, hb)}
    report["exact_pair_cross_split_overlap"] = _cross_overlap(dir_sets)
    report["symmetric_pair_cross_split_overlap"] = _cross_overlap(sym_sets)
    report["total_leakage_violations"] = int(sum(report.values()))
    return report


def build_sentence_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute class counts and percentages overall and per split."""
    rows: list[dict[str, Any]] = []
    for sp in ("all", "train", "val", "test"):
        sub = df if sp == "all" else df[df["split"] == sp]
        total = max(len(sub), 1)
        counts = sub["category"].value_counts().to_dict() if not sub.empty else {}
        for cat in TARGET_CATEGORIES:
            cnt = int(counts.get(cat, 0))
            rows.append(
                {
                    "split": sp,
                    "category": cat,
                    "count": cnt,
                    "percentage": round((cnt / total) * 100.0, 2) if len(sub) > 0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _load_source_frames(
    config: SentenceDatasetConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read verified CSV splits (refusing LFS pointers) and record version provenance."""
    root = Path(config.datasets_dir)
    keys = [
        "plagiarism_train",
        "plagiarism_val",
        "plagiarism_test",
        "mrpc_train",
        "mrpc_val",
        "mrpc_test",
    ]
    if config.include_webis_accepted:
        keys.extend(["webis_cpc11_train", "webis_cpc11_val", "webis_cpc11_test"])

    frames: list[pd.DataFrame] = []
    provenance: dict[str, Any] = {}
    for key in keys:
        path = root / EXPECTED_SOURCE_FILES[key]
        df = read_verified_csv(path)
        provenance[key] = {
            "path": str(EXPECTED_SOURCE_FILES[key]),
            "sha256": compute_file_sha256(path),
            "bytes": int(path.stat().st_size),
            "rows": int(len(df)),
        }
        frames.append(df)

    return pd.concat(frames, ignore_index=True), provenance


def build_sentence_level_dataset(
    config: SentenceDatasetConfig | None = None,
    *,
    source_df: pd.DataFrame | None = None,
    source_provenance: Mapping[str, Any] | None = None,
    semantic_sim_fn: SemanticSimFn | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Build the reproducible sentence-level dataset without modifying existing datasets."""
    cfg = config or SentenceDatasetConfig()

    # Safety guard: refuse to overwrite processed/ or test/ directories
    out_dir = Path(cfg.output_dir).resolve()
    datasets_root = Path(cfg.datasets_dir).resolve()
    for protected_name in ("processed", "test", "raw"):
        protected = (datasets_root / protected_name).resolve()
        if out_dir == protected or protected in out_dir.parents:
            raise ValueError(
                f"Refusing to write sentence-level outputs into protected directory {protected}. "
                "Use a separate output_dir such as `datasets/sentence_level`."
            )

    if source_df is None:
        raw_df, provenance = _load_source_frames(cfg)
    else:
        raw_df = source_df.copy()
        provenance = dict(source_provenance or {"in_memory_source": {"rows": len(raw_df)}})

    kept_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    alignment_audit: dict[str, int] = {
        "input_parent_rows": int(len(raw_df)),
        "mapped_parent_rows": 0,
        "excluded_parent_rows": 0,
        "unaligned_sentences_dropped": 0,
        "extracted_sentence_pairs_raw": 0,
    }

    for row in raw_df.itertuples(index=False):
        dataset_source = str(getattr(row, "dataset_source", ""))
        label = int(getattr(row, "label", -1))
        label_name = str(getattr(row, "label_name", ""))
        fine_label = str(getattr(row, "fine_label", ""))
        pair_id = str(getattr(row, "pair_id", ""))
        text_a = "" if pd.isna(getattr(row, "text_a", "")) else str(getattr(row, "text_a", ""))
        text_b = "" if pd.isna(getattr(row, "text_b", "")) else str(getattr(row, "text_b", ""))

        mapping = map_source_to_category(
            dataset_source,
            label,
            fine_label,
            include_paraphrase_corpora=cfg.include_paraphrase_corpora,
            include_webis_accepted=cfg.include_webis_accepted,
        )
        category = mapping["category"]
        if category is None:
            alignment_audit["excluded_parent_rows"] += 1
            reason = str(mapping["exclusion_reason"])
            exclusion_counts[reason] += 1
            excluded_rows.append(
                {
                    "parent_pair_id": pair_id,
                    "dataset_source": dataset_source,
                    "original_label": label,
                    "original_fine_label": fine_label,
                    "exclusion_reason": reason,
                    "review_required": bool(mapping["review_required"]),
                }
            )
            continue

        alignment_audit["mapped_parent_rows"] += 1
        matches, dropped = align_sentences_between_passages(
            text_a,
            text_b,
            category=category,
            config=cfg,
            semantic_sim_fn=semantic_sim_fn,
        )
        alignment_audit["unaligned_sentences_dropped"] += dropped

        if not matches:
            exclusion_counts["no_aligned_sentences"] += 1
            excluded_rows.append(
                {
                    "parent_pair_id": pair_id,
                    "dataset_source": dataset_source,
                    "original_label": label,
                    "original_fine_label": fine_label,
                    "exclusion_reason": "no_aligned_sentences",
                    "review_required": True,
                }
            )
            continue

        for m_idx, match in enumerate(matches):
            norm_a = normalize_text(match["text_a"])
            norm_b = normalize_text(match["text_b"])
            w_a = len(norm_a.split())
            w_b = len(norm_b.split())
            kept_rows.append(
                {
                    "sentence_pair_id": f"{pair_id}__s{m_idx:03d}",
                    "parent_pair_id": pair_id,
                    "parent_group_id": str(getattr(row, "group_id", "")),
                    "dataset_source": dataset_source,
                    "original_task_type": str(getattr(row, "task_type", "")),
                    "original_split": str(getattr(row, "split", "")),
                    "original_label": label,
                    "original_label_name": label_name,
                    "original_fine_label": fine_label,
                    "obfuscation": str(getattr(row, "obfuscation", "")),
                    "category": category,
                    "is_plagiarism": int(mapping["is_plagiarism"]),
                    "label_origin": str(mapping["label_origin"]),
                    "review_required": bool(mapping["review_required"]),
                    "text_a": match["text_a"],
                    "text_b": match["text_b"],
                    "text_a_norm": norm_a,
                    "text_b_norm": norm_b,
                    "source_doc_id": str(getattr(row, "source_doc_id", "")),
                    "candidate_doc_id": str(getattr(row, "candidate_doc_id", "")),
                    "parent_source_offset": getattr(row, "source_offset", np.nan),
                    "parent_suspicious_offset": getattr(row, "suspicious_offset", np.nan),
                    "source_sentence_index": int(match["source_sentence_index"]),
                    "candidate_sentence_index": int(match["candidate_sentence_index"]),
                    "alignment_method": str(match["alignment_method"]),
                    "alignment_score": float(match["alignment_score"]),
                    "len_a_chars": len(norm_a),
                    "len_b_chars": len(norm_b),
                    "len_a_words": w_a,
                    "len_b_words": w_b,
                    "length_ratio": round(len(norm_b) / len(norm_a), 4) if len(norm_a) > 0 else 0.0,
                    "group_id": "",
                    "split": "",
                    "dataset_version": DATASET_PIPELINE_VERSION,
                }
            )

    alignment_audit["extracted_sentence_pairs_raw"] = len(kept_rows)
    df_all = pd.DataFrame(kept_rows, columns=SENTENCE_DATASET_COLUMNS)
    df_dedup, dedup_audit = deduplicate_sentence_pairs(df_all)
    df_grouped = assign_source_groups(df_dedup, group_prefix="sent")
    df_split = split_sentence_dataset_stratified(
        df_grouped,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_state=cfg.random_state,
    )
    df_split = df_split[SENTENCE_DATASET_COLUMNS].reset_index(drop=True)
    leakage = verify_sentence_dataset_leakage(df_split)
    class_dist = build_sentence_class_distribution(df_split)
    excluded_df = pd.DataFrame(excluded_rows)

    stats: dict[str, Any] = {
        "dataset_version": DATASET_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "source_provenance": provenance,
        "alignment_audit": alignment_audit,
        "exclusion_counts": dict(exclusion_counts),
        "dedup_audit": dedup_audit,
        "final_row_count": int(len(df_split)),
        "split_counts": {
            sp: int((df_split["split"] == sp).sum()) for sp in ("train", "val", "test")
        },
        "unique_groups_total": int(df_split["group_id"].nunique()) if not df_split.empty else 0,
        "categories_present": sorted(df_split["category"].unique().tolist()) if not df_split.empty else [],
        "leakage_checks": leakage,
    }

    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        for sp in ("train", "val", "test"):
            df_split[df_split["split"] == sp].to_csv(
                out_dir / f"sentence_{sp}.csv", index=False
            )
        excluded_df.to_csv(out_dir / "sentence_excluded_review.csv", index=False)
        class_dist.to_csv(out_dir / "sentence_class_distribution.csv", index=False)
        (out_dir / "sentence_leakage_report.json").write_text(
            json.dumps(leakage, indent=2), encoding="utf-8"
        )
        (out_dir / "sentence_dataset_stats.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )

    return {
        "data": df_split,
        "excluded": excluded_df,
        "class_distribution": class_dist,
        "leakage_report": leakage,
        "stats": stats,
    }
