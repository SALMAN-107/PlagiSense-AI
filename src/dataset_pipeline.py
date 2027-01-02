"""Module 1: Dataset Collection, Exploration, Cleaning, Preparation, and Leak-Free Splitting.

Supports the three core corpora for PlagiSense-AI:
1. PAN Plagiarism Corpus 2011 (PAN-PC-11) -> External Plagiarism Detection
2. Webis Crowd Paraphrase Corpus 2011 (Webis-CPC-11) -> Paraphrase Identification
3. Microsoft Research Paraphrase Corpus (MRPC) -> Paraphrase Identification

Design invariants:
- Never assume all datasets share the same schema or annotation semantics.
- Never label paraphrases (MRPC / Webis-CPC-11) as plagiarism.
- Always preserve original text (`text_a`, `text_b`) alongside normalized text (`text_a_norm`, `text_b_norm`).
- Always preserve source and document identifiers (`source_doc_id`, `candidate_doc_id`, offsets, metadata).
- Always prevent data leakage across train/val/test via connected-component group splitting.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# Project directory defaults (relative to repository root)
DEFAULT_RAW_DIR = Path("datasets/raw")
DEFAULT_PROCESSED_DIR = Path("datasets/processed")
DEFAULT_TEST_DIR = Path("datasets/test")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_FIGURES_DIR = Path("reports/figures")

# Standard column ordering for downstream PlagiSense-AI compatibility
STANDARD_PAIR_COLUMNS = [
    "pair_id",
    "dataset_source",
    "task_type",
    "label",
    "label_name",
    "fine_label",
    "text_a",
    "text_b",
    "text_a_norm",
    "text_b_norm",
    "source_doc_id",
    "candidate_doc_id",
    "source_offset",
    "source_length",
    "suspicious_offset",
    "suspicious_length",
    "source_language",
    "candidate_language",
    "obfuscation",
    "metadata_json",
    "len_a_chars",
    "len_b_chars",
    "len_a_words",
    "len_b_words",
    "length_ratio",
    "group_id",
    "split",
]

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)


def resolve_project_root(start: Path | str | None = None) -> Path:
    """Locate the PlagiSense-AI repository root regardless of notebook working directory."""
    cur = Path(start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "datasets").is_dir() and (candidate / "src").is_dir():
            return candidate
    return cur


def normalize_text(text: Any) -> str:
    """Normalize Unicode, punctuation variants, control chars, and whitespace without mutating case."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_PUNCT_MAP)
    s = _CONTROL_CHARS_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def text_sha1(text: str) -> str:
    """Return a short deterministic SHA-1 digest for text deduplication and grouping."""
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def read_pan_text(path: Path | str) -> str:
    """Read a PAN-PC-11 UTF-8 text file preserving exact newline offsets matching XML annotations."""
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        return fh.read()


def inspect_raw_datasets(raw_dir: Path | str = DEFAULT_RAW_DIR) -> dict[str, Any]:
    """Inspect on-disk directory and file counts for PAN-PC-11, Webis-CPC-11, and MRPC."""
    raw_path = Path(raw_dir)
    inventory: dict[str, Any] = {}

    # 1. PAN-PC-11
    pan_dir = raw_path / "pan-plagiarism-corpus-2011"
    ext_dir = pan_dir / "external-detection-corpus"
    int_dir = pan_dir / "intrinsic-detection-corpus"

    def _scan_pan_subdir(base: Path) -> dict[str, Any]:
        if not base.exists():
            return {"exists": False, "parts": 0, "populated_parts": 0, "txt_files": 0, "xml_files": 0}
        parts = [p for p in base.iterdir() if p.is_dir()]
        populated = 0
        txt_count = 0
        xml_count = 0
        for p in parts:
            files = list(os.scandir(p))
            if files:
                populated += 1
            for entry in files:
                if entry.name.endswith(".txt"):
                    txt_count += 1
                elif entry.name.endswith(".xml"):
                    xml_count += 1
        return {
            "exists": True,
            "parts": len(parts),
            "populated_parts": populated,
            "txt_files": txt_count,
            "xml_files": xml_count,
        }

    inventory["pan_pc_11"] = {
        "exists": pan_dir.exists(),
        "external_source": _scan_pan_subdir(ext_dir / "source-document"),
        "external_suspicious": _scan_pan_subdir(ext_dir / "suspicious-document"),
        "intrinsic_suspicious": _scan_pan_subdir(int_dir / "suspicious-document"),
    }

    # 2. Webis-CPC-11
    webis_dir = raw_path / "Webis-CPC-11"
    if webis_dir.exists():
        w_entries = list(os.scandir(webis_dir))
        suffix_counts = Counter(
            e.name.split("-", 1)[1] if "-" in e.name else e.name for e in w_entries if e.is_file()
        )
        inventory["webis_cpc_11"] = {
            "exists": True,
            "total_files": len(w_entries),
            "suffix_counts": dict(suffix_counts),
        }
    else:
        inventory["webis_cpc_11"] = {"exists": False, "total_files": 0}

    # 3. MRPC
    mrpc_dir = raw_path / "mrpc"
    if mrpc_dir.exists():
        mrpc_files = {e.name: e.stat().st_size for e in os.scandir(mrpc_dir) if e.is_file()}
        inventory["mrpc"] = {"exists": True, "files": mrpc_files}
    else:
        inventory["mrpc"] = {"exists": False, "files": {}}

    return inventory


def _parse_pan_xml(xml_path: str) -> dict[str, Any]:
    """Parse one PAN-PC-11 XML document annotation file quickly."""
    with open(xml_path, "rb") as fh:
        raw_bytes = fh.read()
    root = ET.fromstring(raw_bytes)
    doc_ref = root.attrib.get("reference", os.path.basename(xml_path)[:-4] + ".txt")
    about_authors = ""
    about_title = ""
    about_lang = ""
    plag_features: list[dict[str, Any]] = []

    for feat in root.findall(".//feature"):
        fname = feat.attrib.get("name", "")
        if fname == "about":
            about_authors = feat.attrib.get("authors", "")
            about_title = feat.attrib.get("title", "")
            about_lang = feat.attrib.get("lang", "")
        elif fname == "plagiarism":
            plag_features.append(
                {
                    "type": feat.attrib.get("type", "unknown"),
                    "obfuscation": feat.attrib.get("obfuscation", "not_applicable"),
                    "this_language": feat.attrib.get("this_language", "unknown"),
                    "this_offset": int(feat.attrib.get("this_offset", -1)),
                    "this_length": int(feat.attrib.get("this_length", -1)),
                    "source_reference": feat.attrib.get("source_reference", ""),
                    "source_language": feat.attrib.get("source_language", "unknown"),
                    "source_offset": int(feat.attrib.get("source_offset", -1)),
                    "source_length": int(feat.attrib.get("source_length", -1)),
                }
            )

    return {
        "xml_path": xml_path,
        "doc_ref": doc_ref,
        "authors": about_authors,
        "title": about_title,
        "lang": about_lang,
        "plagiarism_features": plag_features,
    }


def scan_pan_corpus(
    pan_dir: Path | str = DEFAULT_RAW_DIR / "pan-plagiarism-corpus-2011",
    max_workers: int = 8,
    cache_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan PAN-PC-11 external detection corpus into document metadata and plagiarism annotation tables.

    Returns:
        docs_df: One row per source or suspicious document found on disk.
        ann_df: One row per <feature name="plagiarism"> element across all suspicious XML files.
    """
    ext_dir = Path(pan_dir) / "external-detection-corpus"
    src_root = ext_dir / "source-document"
    susp_root = ext_dir / "suspicious-document"

    if cache_dir is not None:
        cdir = Path(cache_dir)
        docs_cache = cdir / "_cache_pan_documents.csv"
        ann_cache = cdir / "_cache_pan_annotations.csv"
        if docs_cache.exists() and ann_cache.exists():
            return pd.read_csv(docs_cache), pd.read_csv(ann_cache)

    src_txts: dict[str, tuple[str, str, int]] = {}
    src_xmls: dict[str, tuple[str, str]] = {}
    for part_dir in sorted(src_root.iterdir()):
        if not part_dir.is_dir():
            continue
        for entry in os.scandir(part_dir):
            if entry.name.endswith(".txt"):
                src_txts[entry.name[:-4]] = (entry.path, part_dir.name, entry.stat().st_size)
            elif entry.name.endswith(".xml"):
                src_xmls[entry.name[:-4]] = (entry.path, part_dir.name)

    susp_txts: dict[str, tuple[str, str, int]] = {}
    susp_xmls: dict[str, tuple[str, str]] = {}
    for part_dir in sorted(susp_root.iterdir()):
        if not part_dir.is_dir():
            continue
        for entry in os.scandir(part_dir):
            if entry.name.endswith(".txt"):
                susp_txts[entry.name[:-4]] = (entry.path, part_dir.name, entry.stat().st_size)
            elif entry.name.endswith(".xml"):
                susp_xmls[entry.name[:-4]] = (entry.path, part_dir.name)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        src_parsed = list(pool.map(_parse_pan_xml, [v[0] for v in src_xmls.values()]))
        susp_parsed = list(pool.map(_parse_pan_xml, [v[0] for v in susp_xmls.values()]))

    src_meta_by_id = {os.path.basename(item["xml_path"])[:-4]: item for item in src_parsed}
    susp_meta_by_id = {os.path.basename(item["xml_path"])[:-4]: item for item in susp_parsed}

    doc_rows: list[dict[str, Any]] = []
    for doc_base in sorted(set(src_txts) | set(src_xmls)):
        txt_info = src_txts.get(doc_base)
        xml_info = src_xmls.get(doc_base)
        meta = src_meta_by_id.get(doc_base, {})
        doc_rows.append(
            {
                "doc_id": f"{doc_base}.txt",
                "doc_base": doc_base,
                "role": "source",
                "part": txt_info[1] if txt_info else (xml_info[1] if xml_info else ""),
                "has_txt": txt_info is not None,
                "has_xml": xml_info is not None,
                "txt_path": txt_info[0] if txt_info else "",
                "xml_path": xml_info[0] if xml_info else "",
                "file_bytes": txt_info[2] if txt_info else 0,
                "lang": meta.get("lang", ""),
                "title": meta.get("title", ""),
                "authors": meta.get("authors", ""),
                "num_plagiarism_features": 0,
            }
        )

    ann_rows: list[dict[str, Any]] = []
    available_src_names = {f"{k}.txt" for k in src_txts}

    for doc_base in sorted(set(susp_txts) | set(susp_xmls)):
        txt_info = susp_txts.get(doc_base)
        xml_info = susp_xmls.get(doc_base)
        meta = susp_meta_by_id.get(doc_base, {})
        plag_feats = meta.get("plagiarism_features", [])
        susp_doc_name = f"{doc_base}.txt"
        doc_rows.append(
            {
                "doc_id": susp_doc_name,
                "doc_base": doc_base,
                "role": "suspicious",
                "part": txt_info[1] if txt_info else (xml_info[1] if xml_info else ""),
                "has_txt": txt_info is not None,
                "has_xml": xml_info is not None,
                "txt_path": txt_info[0] if txt_info else "",
                "xml_path": xml_info[0] if xml_info else "",
                "file_bytes": txt_info[2] if txt_info else 0,
                "lang": meta.get("lang", ""),
                "title": meta.get("title", ""),
                "authors": meta.get("authors", ""),
                "num_plagiarism_features": len(plag_feats),
            }
        )
        for idx, pf in enumerate(plag_feats):
            sref = pf["source_reference"]
            ann_rows.append(
                {
                    "annotation_id": f"{doc_base}_p{idx:03d}",
                    "suspicious_doc_id": susp_doc_name,
                    "suspicious_part": txt_info[1] if txt_info else "",
                    "suspicious_txt_path": txt_info[0] if txt_info else "",
                    "source_doc_id": sref,
                    "source_file_exists": sref in available_src_names,
                    "type": pf["type"],
                    "obfuscation": pf["obfuscation"],
                    "this_language": pf["this_language"],
                    "source_language": pf["source_language"],
                    "this_offset": pf["this_offset"],
                    "this_length": pf["this_length"],
                    "source_offset": pf["source_offset"],
                    "source_length": pf["source_length"],
                }
            )

    docs_df = pd.DataFrame(doc_rows)
    ann_df = pd.DataFrame(ann_rows)

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        docs_df.to_csv(cdir / "_cache_pan_documents.csv", index=False)
        ann_df.to_csv(cdir / "_cache_pan_annotations.csv", index=False)

    return docs_df, ann_df


def _intervals_overlap(a_start: int, a_len: int, existing: list[tuple[int, int]]) -> bool:
    a_end = a_start + a_len
    for b_start, b_end in existing:
        if a_start < b_end and b_start < a_end:
            return True
    return False


def build_pan_plagiarism_pairs(
    docs_df: pd.DataFrame,
    ann_df: pd.DataFrame,
    include_crosslingual: bool = False,
    neg_to_pos_ratio: float = 1.0,
    hard_negative_ratio: float = 0.35,
    max_hard_neg_word_ngram: float = 0.55,
    max_hard_neg_tfidf: float = 0.72,
    min_hard_neg_tfidf: float = 0.18,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract verified PAN-PC-11 passage pairs and construct balanced hard + easy negatives.

    Fixes the easy-random-negative weakness by reserving `hard_negative_ratio` (default 0.35)
    of negative pairs for **in-pool lexical hard negatives** (high TF-IDF shared terminology
    across unrelated verified documents in the same disjoint pool, strictly guarded against
    exact/near-verbatim contamination). Set `hard_negative_ratio=0.0` for legacy random-only
    sampling.

    Returns:
        mono_df: Monolingual English (en -> en) plagiarism + negative pairs.
        cross_df: Cross-lingual translation (es/de -> en) positive passages with available sources.
    """
    if not (0.0 <= hard_negative_ratio <= 1.0):
        raise ValueError(f"hard_negative_ratio must lie in [0, 1], got {hard_negative_ratio}")
    rng = np.random.default_rng(random_state)

    src_paths = (
        docs_df[(docs_df["role"] == "source") & (docs_df["has_txt"])]
        .set_index("doc_id")["txt_path"]
        .to_dict()
    )
    susp_paths = (
        docs_df[(docs_df["role"] == "suspicious") & (docs_df["has_txt"])]
        .set_index("doc_id")["txt_path"]
        .to_dict()
    )

    # Cache file text reads in memory (at most ~854 sources + ~1,322 suspicious docs)
    text_cache: dict[str, str] = {}

    def _get_text(doc_id: str, path_map: dict[str, str]) -> str:
        if doc_id not in text_cache:
            text_cache[doc_id] = read_pan_text(path_map[doc_id])
        return text_cache[doc_id]

    # Build forbidden (susp, src) pairs and occupied intervals per suspicious doc across ALL annotations
    plag_pairs_all = set(zip(ann_df["suspicious_doc_id"], ann_df["source_doc_id"]))
    susp_occupied: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in ann_df.itertuples(index=False):
        if row.this_offset >= 0 and row.this_length > 0:
            susp_occupied[row.suspicious_doc_id].append(
                (int(row.this_offset), int(row.this_offset) + int(row.this_length))
            )

    avail = ann_df[ann_df["source_file_exists"]].copy()
    pos_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []

    for row in avail.itertuples(index=False):
        if row.suspicious_doc_id not in susp_paths or row.source_doc_id not in src_paths:
            continue
        susp_txt = _get_text(row.suspicious_doc_id, susp_paths)
        src_txt = _get_text(row.source_doc_id, src_paths)

        so, sl = int(row.source_offset), int(row.source_length)
        to, tl = int(row.this_offset), int(row.this_length)
        if so < 0 or sl <= 0 or to < 0 or tl <= 0:
            continue
        if so + sl > len(src_txt) or to + tl > len(susp_txt):
            continue

        passage_src = src_txt[so : so + sl]
        passage_susp = susp_txt[to : to + tl]
        fine = (
            f"{row.type}_{row.obfuscation}"
            if row.type == "artificial"
            else str(row.type)
        )
        record = {
            "pair_id": f"pan_{row.annotation_id}",
            "dataset_source": "pan_pc_11",
            "task_type": "plagiarism_detection",
            "label": 1,
            "label_name": "plagiarism",
            "fine_label": fine,
            "text_a": passage_src,
            "text_b": passage_susp,
            "source_doc_id": row.source_doc_id,
            "candidate_doc_id": row.suspicious_doc_id,
            "source_offset": so,
            "source_length": sl,
            "suspicious_offset": to,
            "suspicious_length": tl,
            "source_language": row.source_language,
            "candidate_language": row.this_language,
            "obfuscation": row.obfuscation,
            "metadata_json": f'{{"type": "{row.type}", "obfuscation": "{row.obfuscation}"}}',
        }
        if row.source_language == "en" and row.this_language == "en":
            pos_rows.append(record)
        else:
            cross_rows.append(record)

    mono_pos_df = pd.DataFrame(pos_rows)
    cross_df = pd.DataFrame(cross_rows)

    # Construct balanced verified negative (non-plagiarism) pairs WITHOUT bridging positive components
    # across split boundaries. First partition positive bipartite components into 3 disjoint pools (70/15/15),
    # then assign unused English sources and clean suspicious docs into the same 3 pools and sample
    # negatives strictly within each pool's disjoint document set.
    n_neg_target = int(round(len(mono_pos_df) * neg_to_pos_ratio))
    en_sources_all = docs_df[
        (docs_df["role"] == "source")
        & (docs_df["has_txt"])
        & (docs_df["lang"] == "en")
        & (docs_df["file_bytes"] >= 1000)
    ]["doc_id"].tolist()
    clean_susps_all = docs_df[
        (docs_df["role"] == "suspicious")
        & (docs_df["has_txt"])
        & (docs_df["lang"] == "en")
        & (docs_df["num_plagiarism_features"] == 0)
        & (docs_df["file_bytes"] >= 1000)
    ]["doc_id"].tolist()
    plag_susps_all = docs_df[
        (docs_df["role"] == "suspicious")
        & (docs_df["has_txt"])
        & (docs_df["lang"] == "en")
        & (docs_df["num_plagiarism_features"] > 0)
        & (docs_df["file_bytes"] >= 2000)
    ]["doc_id"].tolist()

    # Build connected components over positive English pairs
    pos_adj: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for r in mono_pos_df.itertuples(index=False):
        u = ("src", r.source_doc_id)
        v = ("susp", r.candidate_doc_id)
        pos_adj[u].add(v)
        pos_adj[v].add(u)

    pos_vis: set[tuple[str, str]] = set()
    node_to_cid: dict[tuple[str, str], int] = {}
    cid_to_nodes: dict[int, list[tuple[str, str]]] = defaultdict(list)
    cid = 0
    for node in pos_adj:
        if node not in pos_vis:
            stack = [node]
            pos_vis.add(node)
            while stack:
                cur = stack.pop()
                node_to_cid[cur] = cid
                cid_to_nodes[cid].append(cur)
                for nxt in pos_adj[cur]:
                    if nxt not in pos_vis:
                        pos_vis.add(nxt)
                        stack.append(nxt)
            cid += 1

    cid_counts = Counter(node_to_cid[("src", r.source_doc_id)] for r in mono_pos_df.itertuples(index=False))
    sorted_cids = [c for c, _ in cid_counts.most_common()]
    pool_targets = {0: len(mono_pos_df) * 0.70, 1: len(mono_pos_df) * 0.15, 2: len(mono_pos_df) * 0.15}
    pool_pos_counts = {0: 0, 1: 0, 2: 0}
    cid_to_pool: dict[int, int] = {}
    for c in sorted_cids:
        cnt = cid_counts[c]
        best_p = max((0, 1, 2), key=lambda p: (pool_targets[p] - pool_pos_counts[p]) / max(pool_targets[p], 1.0))
        cid_to_pool[c] = best_p
        pool_pos_counts[best_p] += cnt

    pool_sources: dict[int, list[str]] = {0: [], 1: [], 2: []}
    pool_plag_susps: dict[int, list[str]] = {0: [], 1: [], 2: []}
    used_sources: set[str] = set()
    used_susps: set[str] = set()
    plag_susp_set = set(plag_susps_all)
    en_source_set = set(en_sources_all)

    for c, nodes in cid_to_nodes.items():
        p = cid_to_pool[c]
        for kind, doc_id in nodes:
            if kind == "src" and doc_id in en_source_set:
                pool_sources[p].append(doc_id)
                used_sources.add(doc_id)
            elif kind == "susp":
                used_susps.add(doc_id)
                if doc_id in plag_susp_set:
                    pool_plag_susps[p].append(doc_id)

    # Distribute remaining unused English sources and clean suspicious docs proportionally (70/15/15)
    unused_sources = [s for s in en_sources_all if s not in used_sources]
    rng.shuffle(unused_sources)
    n_us = len(unused_sources)
    s_cut1, s_cut2 = int(0.70 * n_us), int(0.85 * n_us)
    pool_sources[0].extend(unused_sources[:s_cut1])
    pool_sources[1].extend(unused_sources[s_cut1:s_cut2])
    pool_sources[2].extend(unused_sources[s_cut2:])

    clean_shuffled = list(clean_susps_all)
    rng.shuffle(clean_shuffled)
    n_cs = len(clean_shuffled)
    c_cut1, c_cut2 = int(0.70 * n_cs), int(0.85 * n_cs)
    pool_clean_susps = {
        0: clean_shuffled[:c_cut1],
        1: clean_shuffled[c_cut1:c_cut2],
        2: clean_shuffled[c_cut2:],
    }

    pos_lengths = mono_pos_df["suspicious_length"].to_numpy()
    neg_rows: list[dict[str, Any]] = []
    seen_neg_pairs: set[tuple[str, str, int, int]] = set()

    # Sample negatives strictly within each pool, keeping source degrees small in val/test
    pool_neg_targets = {
        p: int(round(pool_pos_counts[p] * neg_to_pos_ratio)) for p in (0, 1, 2)
    }
    # Adjust rounding so total matches n_neg_target
    diff = n_neg_target - sum(pool_neg_targets.values())
    pool_neg_targets[0] += diff

    for p in (0, 1, 2):
        target_p = pool_neg_targets[p]
        srcs_p = pool_sources[p]
        clean_p = pool_clean_susps[p]
        plag_p = pool_plag_susps[p]
        if not srcs_p or (not clean_p and not plag_p):
            continue

        hard_target_p = int(round(target_p * hard_negative_ratio))
        collected_p = 0
        collected_hard_p = 0

        # Pass A: Mine in-pool lexical hard negatives (shared terminology/topic, NOT copied)
        # strictly within pool p so train/val/test components can never bridge.
        if hard_target_p > 0 and len(srcs_p) >= 2 and (clean_p or plag_p):
            from src.exact_matching import find_exact_match
            from src.semantic_detection import compute_word_ngram_similarity
            from src.similarity import build_tfidf_index

            # Build a bounded candidate passage bank per pool for fast sparse TF-IDF matching
            bank_items: list[dict[str, Any]] = []
            max_src_bank = min(len(srcs_p), max(hard_target_p * 3, 60))
            sampled_srcs = rng.choice(srcs_p, size=max_src_bank, replace=False).tolist()
            for s_idx, s_doc in enumerate(sampled_srcs):
                stxt = _get_text(s_doc, src_paths)
                tlen = int(rng.choice(pos_lengths))
                tlen = max(150, min(tlen, len(stxt) // 2))
                if tlen < 150 or len(stxt) <= tlen:
                    continue
                so = int(rng.integers(0, len(stxt) - tlen))
                frag = stxt[so : so + tlen]
                if len(frag.strip()) < 100:
                    continue
                bank_items.append(
                    {"id": f"src_{p}_{s_idx}", "doc_id": s_doc, "offset": so, "length": tlen, "text": frag}
                )

            if len(bank_items) >= 2:
                tfidf_bank = build_tfidf_index({it["id"]: it["text"] for it in bank_items})
                bank_by_id = {it["id"]: it for it in bank_items}
                attempts_h = 0
                max_attempts_h = max(hard_target_p * 20, 200)
                while collected_hard_p < hard_target_p and attempts_h < max_attempts_h:
                    attempts_h += 1
                    use_clean_h = bool(clean_p) and (collected_hard_p % 2 == 0 or not plag_p)
                    susp_id = (clean_p if use_clean_h else plag_p)[
                        int(rng.integers(0, len(clean_p if use_clean_h else plag_p)))
                    ]
                    susp_txt = _get_text(susp_id, susp_paths)
                    tlen = int(rng.choice(pos_lengths))
                    tlen = max(150, min(tlen, len(susp_txt) // 2))
                    if tlen < 150 or len(susp_txt) <= tlen:
                        continue
                    to = int(rng.integers(0, len(susp_txt) - tlen))
                    if not use_clean_h and _intervals_overlap(to, tlen, susp_occupied[susp_id]):
                        continue
                    passage_susp = susp_txt[to : to + tlen]
                    if len(passage_susp.strip()) < 100:
                        continue

                    tf_hits = tfidf_bank.query(
                        passage_susp,
                        top_k=5,
                        min_similarity=min_hard_neg_tfidf,
                    )
                    for hit in tf_hits:
                        b_item = bank_by_id[str(hit["doc_id"])]
                        src_id = b_item["doc_id"]
                        so = int(b_item["offset"])
                        slen = int(b_item["length"])
                        if (susp_id, src_id) in plag_pairs_all or susp_id == src_id:
                            continue
                        key = (src_id, susp_id, so, to)
                        if key in seen_neg_pairs:
                            continue
                        tf_sim = float(hit["tfidf_cosine_similarity"])
                        if tf_sim >= max_hard_neg_tfidf:
                            continue
                        passage_src = b_item["text"]
                        wng_sim = float(compute_word_ngram_similarity(passage_src, passage_susp, n=2))
                        if wng_sim >= max_hard_neg_word_ngram:
                            continue
                        if find_exact_match(passage_src, passage_susp, min_substring_words=8)["is_exact_match"]:
                            continue

                        seen_neg_pairs.add(key)
                        neg_idx = len(neg_rows)
                        collected_hard_p += 1
                        collected_p += 1
                        neg_rows.append(
                            {
                                "pair_id": f"pan_neg_{neg_idx:05d}",
                                "dataset_source": "pan_pc_11",
                                "task_type": "plagiarism_detection",
                                "label": 0,
                                "label_name": "non_plagiarism",
                                "fine_label": "negative_hard_lexical",
                                "text_a": passage_src,
                                "text_b": passage_susp,
                                "source_doc_id": src_id,
                                "candidate_doc_id": susp_id,
                                "source_offset": so,
                                "source_length": slen,
                                "suspicious_offset": to,
                                "suspicious_length": tlen,
                                "source_language": "en",
                                "candidate_language": "en",
                                "obfuscation": "none",
                                "metadata_json": (
                                    f'{{"sampling_strategy": "negative_hard_lexical", '
                                    f'"doc_pool": {p}, '
                                    f'"tfidf_cosine_similarity": {tf_sim:.4f}, '
                                    f'"word_ngram_similarity": {wng_sim:.4f}, '
                                    f'"review_required": true}}'
                                ),
                            }
                        )
                        break

        # Pass B: Fill remaining negative quota with clean / non-overlapping random negatives
        attempts = 0
        max_attempts = max((target_p - collected_p) * 30, 500)
        rem_target = target_p - collected_p
        rem_collected = 0
        while collected_p < target_p and attempts < max_attempts:
            attempts += 1
            use_clean = rem_collected < (rem_target // 2) or not plag_p
            cand_pool = clean_p if use_clean else plag_p
            susp_id = cand_pool[int(rng.integers(0, len(cand_pool)))]
            src_id = srcs_p[int(rng.integers(0, len(srcs_p)))]

            if (susp_id, src_id) in plag_pairs_all:
                continue

            susp_txt = _get_text(susp_id, susp_paths)
            src_txt = _get_text(src_id, src_paths)
            target_len = int(rng.choice(pos_lengths))
            target_len = max(150, min(target_len, len(susp_txt) // 2, len(src_txt) // 2))
            if target_len < 150:
                continue

            to = int(rng.integers(0, len(susp_txt) - target_len))
            if not use_clean and _intervals_overlap(to, target_len, susp_occupied[susp_id]):
                continue

            so = int(rng.integers(0, len(src_txt) - target_len))
            key = (src_id, susp_id, so, to)
            if key in seen_neg_pairs:
                continue

            passage_src = src_txt[so : so + target_len]
            passage_susp = susp_txt[to : to + target_len]
            if len(passage_src.strip()) < 100 or len(passage_susp.strip()) < 100:
                continue

            seen_neg_pairs.add(key)
            neg_idx = len(neg_rows)
            collected_p += 1
            rem_collected += 1
            neg_type = "negative_clean_doc" if use_clean else "negative_nonoverlap_span"
            neg_rows.append(
                {
                    "pair_id": f"pan_neg_{neg_idx:05d}",
                    "dataset_source": "pan_pc_11",
                    "task_type": "plagiarism_detection",
                    "label": 0,
                    "label_name": "non_plagiarism",
                    "fine_label": neg_type,
                    "text_a": passage_src,
                    "text_b": passage_susp,
                    "source_doc_id": src_id,
                    "candidate_doc_id": susp_id,
                    "source_offset": so,
                    "source_length": target_len,
                    "suspicious_offset": to,
                    "suspicious_length": target_len,
                    "source_language": "en",
                    "candidate_language": "en",
                    "obfuscation": "none",
                    "metadata_json": f'{{"sampling_strategy": "{neg_type}", "doc_pool": {p}}}',
                }
            )

    neg_df = pd.DataFrame(neg_rows)
    mono_df = pd.concat([mono_pos_df, neg_df], ignore_index=True)
    if include_crosslingual and not cross_df.empty:
        mono_df = pd.concat([mono_df, cross_df], ignore_index=True)

    return mono_df, cross_df


def load_webis_cpc_11(
    webis_dir: Path | str = DEFAULT_RAW_DIR / "Webis-CPC-11",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Load all 7,859 Webis-CPC-11 crowd-sourced paraphrase triplets."""
    wpath = Path(webis_dir)
    ids = sorted(
        {e.name.split("-", 1)[0] for e in os.scandir(wpath) if "-" in e.name},
        key=lambda x: int(x),
    )

    def _read_one(item_id: str) -> dict[str, Any]:
        orig = (wpath / f"{item_id}-original.txt").read_text(encoding="utf-8", errors="replace")
        para = (wpath / f"{item_id}-paraphrase.txt").read_text(encoding="utf-8", errors="replace")
        meta_lines = (wpath / f"{item_id}-metadata.txt").read_text(encoding="utf-8", errors="replace").splitlines()
        meta: dict[str, str] = {}
        for line in meta_lines:
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()

        raw_lbl = meta.get("Paraphrase", "")
        label = 1 if raw_lbl == "Yes" else 0
        hit_id = meta.get("HITId", "")
        worker_id = meta.get("WorkerId", "")
        work_time = meta.get("WorkTimeInSeconds", "")

        return {
            "pair_id": f"webis_{int(item_id):05d}",
            "dataset_source": "webis_cpc_11",
            "task_type": "paraphrase_identification",
            "label": label,
            "label_name": "paraphrase" if label == 1 else "non_paraphrase",
            "fine_label": "accepted_paraphrase" if label == 1 else "rejected_paraphrase",
            "text_a": orig,
            "text_b": para,
            "source_doc_id": f"webis_hit_{hit_id}" if hit_id else f"webis_orig_{item_id}",
            "candidate_doc_id": f"webis_pair_{int(item_id):05d}",
            "source_offset": np.nan,
            "source_length": np.nan,
            "suspicious_offset": np.nan,
            "suspicious_length": np.nan,
            "source_language": "en",
            "candidate_language": "en",
            "obfuscation": "crowdsourced",
            "metadata_json": (
                f'{{"HITId": "{hit_id}", "WorkerId": "{worker_id}", '
                f'"WorkTimeInSeconds": "{work_time}", "raw_paraphrase_flag": "{raw_lbl}"}}'
            ),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_read_one, ids))

    return pd.DataFrame(rows)


def load_mrpc(mrpc_dir: Path | str = DEFAULT_RAW_DIR / "mrpc") -> pd.DataFrame:
    """Load official Microsoft Research Paraphrase Corpus (train + test + sentence metadata)."""
    mpath = Path(mrpc_dir)

    # Load sentence-level provenance metadata if present
    sent_meta: dict[str, dict[str, str]] = {}
    data_file = mpath / "msr_paraphrase_data.txt"
    if data_file.exists():
        with open(data_file, "r", encoding="utf-8-sig", errors="replace") as fh:
            _ = fh.readline()
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 7:
                    sent_meta[parts[0]] = {
                        "author": parts[2],
                        "url": parts[3],
                        "agency": parts[4],
                        "date": parts[5],
                    }

    rows: list[dict[str, Any]] = []
    for split_name, fname in [("train", "msr_paraphrase_train.txt"), ("test", "msr_paraphrase_test.txt")]:
        fpath = mpath / fname
        with open(fpath, "r", encoding="utf-8-sig", errors="replace") as fh:
            _ = fh.readline()
            for idx, line in enumerate(fh):
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) != 5:
                    continue
                quality = int(parts[0])
                id1, id2, s1, s2 = parts[1].strip(), parts[2].strip(), parts[3], parts[4]
                m1 = sent_meta.get(id1, {})
                m2 = sent_meta.get(id2, {})
                url1 = m1.get("url", "").replace('"', "'")
                url2 = m2.get("url", "").replace('"', "'")
                agency1 = m1.get("agency", "").replace('"', "'")
                rows.append(
                    {
                        "pair_id": f"mrpc_{split_name}_{idx:04d}",
                        "dataset_source": "mrpc",
                        "task_type": "paraphrase_identification",
                        "label": quality,
                        "label_name": "paraphrase" if quality == 1 else "non_paraphrase",
                        "fine_label": "mrpc_paraphrase" if quality == 1 else "mrpc_non_paraphrase",
                        "text_a": s1,
                        "text_b": s2,
                        "source_doc_id": f"mrpc_sent_{id1}",
                        "candidate_doc_id": f"mrpc_sent_{id2}",
                        "source_offset": np.nan,
                        "source_length": np.nan,
                        "suspicious_offset": np.nan,
                        "suspicious_length": np.nan,
                        "source_language": "en",
                        "candidate_language": "en",
                        "obfuscation": "newswire_edit",
                        "metadata_json": (
                            f'{{"official_split": "{split_name}", "id1": "{id1}", "id2": "{id2}", '
                            f'"url1": "{url1}", "url2": "{url2}", "agency1": "{agency1}"}}'
                        ),
                    }
                )

    return pd.DataFrame(rows)


def clean_pair_dataframe(
    df: pd.DataFrame,
    min_chars: int = 20,
    min_words: int = 3,
    drop_exact_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a raw pair dataframe while preserving original text and provenance identifiers.

    Steps:
    1. Drop rows with missing text_a, text_b, or label.
    2. Normalize text into `text_a_norm` and `text_b_norm` while preserving `text_a` and `text_b`.
    3. Remove invalid / empty / spam pairs below `min_chars` or `min_words`.
    4. Detect & remove exact duplicate `(text_a_norm, text_b_norm)` pairs (and any conflicting-label duplicates).
    5. Add length statistics (`len_a_chars`, `len_b_chars`, `len_a_words`, `len_b_words`, `length_ratio`).
    """
    audit: dict[str, int] = {"raw_rows": int(len(df))}
    out = df.copy()

    # Step 1: Missing values
    missing_mask = out["text_a"].isna() | out["text_b"].isna() | out["label"].isna()
    audit["missing_value_rows_removed"] = int(missing_mask.sum())
    out = out.loc[~missing_mask].copy()

    # Step 2: Normalize while preserving original text
    out["text_a_norm"] = out["text_a"].map(normalize_text)
    out["text_b_norm"] = out["text_b"].map(normalize_text)

    out["len_a_chars"] = out["text_a_norm"].str.len()
    out["len_b_chars"] = out["text_b_norm"].str.len()
    out["len_a_words"] = out["text_a_norm"].str.split().str.len()
    out["len_b_words"] = out["text_b_norm"].str.split().str.len()
    out["length_ratio"] = np.where(
        out["len_a_chars"] > 0,
        (out["len_b_chars"] / out["len_a_chars"]).round(4),
        0.0,
    )

    # Step 3: Remove invalid/empty/too-short records
    valid_mask = (
        (out["len_a_chars"] >= min_chars)
        & (out["len_b_chars"] >= min_chars)
        & (out["len_a_words"] >= min_words)
        & (out["len_b_words"] >= min_words)
    )
    audit["invalid_short_rows_removed"] = int((~valid_mask).sum())
    out = out.loc[valid_mask].copy()

    # Step 4: Duplicate and label-conflict detection
    out["_pair_hash"] = (
        out["text_a_norm"].map(text_sha1) + "_" + out["text_b_norm"].map(text_sha1)
    )
    label_nunique = out.groupby("_pair_hash")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    audit["conflicting_label_rows_removed"] = int(conflict_mask.sum())
    out = out.loc[~conflict_mask].copy()

    dup_mask = out.duplicated(subset=["_pair_hash"], keep="first")
    audit["exact_duplicate_rows_detected"] = int(dup_mask.sum())
    if drop_exact_duplicates:
        out = out.loc[~dup_mask].copy()
        audit["exact_duplicate_rows_removed"] = audit["exact_duplicate_rows_detected"]
    else:
        audit["exact_duplicate_rows_removed"] = 0

    out = out.drop(columns=["_pair_hash"]).reset_index(drop=True)
    out["label"] = out["label"].astype(int)
    audit["final_clean_rows"] = int(len(out))
    return out, audit


def assign_connected_component_groups(
    df: pd.DataFrame,
    group_prefix: str,
    link_doc_ids: bool = True,
    link_norm_texts: bool = True,
) -> pd.DataFrame:
    """Assign leak-free connected-component group IDs across shared identifiers and texts."""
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

    seen_tokens: dict[str, int] = {}

    def _link(token: str, row_idx: int) -> None:
        if not token:
            return
        if token in seen_tokens:
            union(seen_tokens[token], row_idx)
        else:
            seen_tokens[token] = row_idx

    for idx, row in enumerate(out.itertuples(index=False)):
        if link_doc_ids:
            if getattr(row, "source_doc_id", ""):
                _link(f"doc:{row.source_doc_id}", idx)
            if getattr(row, "candidate_doc_id", ""):
                _link(f"doc:{row.candidate_doc_id}", idx)
        if link_norm_texts:
            _link(f"txt:{text_sha1(row.text_a_norm)}", idx)
            _link(f"txt:{text_sha1(row.text_b_norm)}", idx)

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


def split_by_group_stratified(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Split a dataframe into train/val/test preserving group_id boundaries and class balance."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")

    out = df.copy()
    rng = np.random.default_rng(random_state)
    total_n = len(out)
    global_pos_rate = float(out["label"].mean()) if total_n > 0 else 0.5

    # Summarize each connected component
    grp_stats = (
        out.groupby("group_id", as_index=False)
        .agg(size=("label", "size"), pos=("label", "sum"))
    )
    # Shuffle within equal-size tiers, then sort descending so large components allocate first
    grp_stats["_tie"] = rng.random(len(grp_stats))
    grp_stats = grp_stats.sort_values(by=["size", "_tie"], ascending=[False, True])

    targets = {
        "train": total_n * train_ratio,
        "val": total_n * val_ratio,
        "test": total_n * test_ratio,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    pos_counts = {"train": 0, "val": 0, "test": 0}
    group_to_split: dict[str, str] = {}

    for row in grp_stats.itertuples(index=False):
        g_size = int(row.size)
        g_pos = int(row.pos)

        # Score candidate splits by remaining capacity deficit + positive-rate balance
        best_split = "train"
        best_score = -1e18
        for sp in ("train", "val", "test"):
            rem_ratio = (targets[sp] - counts[sp]) / max(targets[sp], 1.0)
            new_total = counts[sp] + g_size
            new_pos_rate = (pos_counts[sp] + g_pos) / max(new_total, 1)
            balance_penalty = abs(new_pos_rate - global_pos_rate)
            # Strongly discourage overflowing val/test early when giant components exist
            overflow_penalty = max(0.0, (counts[sp] + g_size - targets[sp] * 1.15) / max(targets[sp], 1.0))
            score = rem_ratio - 0.35 * balance_penalty - 2.0 * overflow_penalty
            if score > best_score:
                best_score = score
                best_split = sp

        group_to_split[row.group_id] = best_split
        counts[best_split] += g_size
        pos_counts[best_split] += g_pos

    out["split"] = out["group_id"].map(group_to_split)
    return out


def verify_no_leakage(df: pd.DataFrame, check_doc_ids: bool = True) -> dict[str, int]:
    """Verify zero group, text, and document-ID overlap across train/val/test splits."""
    splits = ["train", "val", "test"]
    leak_report: dict[str, int] = {}

    for col in ["group_id", "text_a_norm", "text_b_norm"]:
        sets = {sp: set(df.loc[df["split"] == sp, col]) for sp in splits}
        overlap = (
            len(sets["train"] & sets["val"])
            + len(sets["train"] & sets["test"])
            + len(sets["val"] & sets["test"])
        )
        leak_report[f"{col}_cross_split_overlap"] = overlap

    if check_doc_ids:
        doc_sets = {}
        for sp in splits:
            sub = df.loc[df["split"] == sp]
            doc_sets[sp] = set(sub["source_doc_id"].dropna()) | set(sub["candidate_doc_id"].dropna())
        doc_overlap = (
            len(doc_sets["train"] & doc_sets["val"])
            + len(doc_sets["train"] & doc_sets["test"])
            + len(doc_sets["val"] & doc_sets["test"])
        )
        leak_report["doc_id_cross_split_overlap"] = doc_overlap

    return leak_report


def enforce_standard_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder and ensure all standard PlagiSense-AI columns exist."""
    out = df.copy()
    for col in STANDARD_PAIR_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[STANDARD_PAIR_COLUMNS]


def summarize_dataset_splits(
    frames: list[tuple[str, pd.DataFrame]],
    audits: dict[str, dict[str, int]] | None = None,
) -> pd.DataFrame:
    """Build a unified summary table covering raw counts, cleaning stats, and split distributions."""
    rows: list[dict[str, Any]] = []
    audits = audits or {}

    for name, df in frames:
        audit = audits.get(name, {})
        for sp in ["all", "train", "val", "test"]:
            sub = df if sp == "all" else df[df["split"] == sp]
            if sub.empty:
                continue
            rows.append(
                {
                    "dataset_name": name,
                    "task_type": str(sub["task_type"].iloc[0]),
                    "split": sp,
                    "raw_rows": audit.get("raw_rows", len(df)) if sp == "all" else np.nan,
                    "removed_rows": (
                        audit.get("raw_rows", len(df)) - audit.get("final_clean_rows", len(df))
                        if sp == "all" and audit
                        else np.nan
                    ),
                    "num_pairs": int(len(sub)),
                    "positive_count": int((sub["label"] == 1).sum()),
                    "negative_count": int((sub["label"] == 0).sum()),
                    "positive_ratio": round(float(sub["label"].mean()), 4),
                    "unique_groups": int(sub["group_id"].nunique()),
                    "unique_source_docs": int(sub["source_doc_id"].nunique()),
                    "unique_candidate_docs": int(sub["candidate_doc_id"].nunique()),
                    "mean_len_a_words": round(float(sub["len_a_words"].mean()), 2),
                    "mean_len_b_words": round(float(sub["len_b_words"].mean()), 2),
                    "median_len_a_words": round(float(sub["len_a_words"].median()), 2),
                    "median_len_b_words": round(float(sub["len_b_words"].median()), 2),
                }
            )
    return pd.DataFrame(rows)


def filter_unreliable_webis_rejected(
    webis_df: pd.DataFrame,
    *,
    min_chars: int = 20,
    min_words: int = 4,
    near_verbatim_word_ngram: float = 0.55,
    exact_span_words: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Audit Webis-CPC-11 `rejected_paraphrase` rows and quarantine unreliable attempts.

    Solves Weakness #2: Raw Webis-CPC-11 `label=0` rows (`Paraphrase: No`) mix:
    - `spam_or_too_short`: blank/short/repetitive MTurk junk entries.
    - `near_verbatim_failed_attempt`: near-copies where workers failed to paraphrase.
    - `low_overlap_rejected`: genuinely divergent rejected attempts.

    Accepted rows preserve all original labels/text and carry explicit provenance flags
    (`reliable_for_plagiarism_negative = False` on all Webis `label=0` rows so rejected
    MTurk attempts can never silently contaminate plagiarism negatives).

    Returns `(cleaned_df, quarantined_df, audit_stats)`.
    """
    from src.exact_matching import find_exact_match
    from src.semantic_detection import compute_word_ngram_similarity

    kept_rows: list[dict[str, Any]] = []
    quarantined_rows: list[dict[str, Any]] = []
    audit: dict[str, int] = {
        "input_rows": int(len(webis_df)),
        "accepted_paraphrases_kept": 0,
        "rejected_low_overlap_kept": 0,
        "quarantined_spam_or_short": 0,
        "quarantined_near_verbatim": 0,
    }

    for row in webis_df.to_dict(orient="records"):
        lbl = int(row.get("label", 0))
        fine = str(row.get("fine_label", "")).strip().lower()
        row["reliable_for_plagiarism_negative"] = False

        if lbl == 1 or fine == "accepted_paraphrase":
            row["webis_rejection_subtype"] = "not_applicable"
            kept_rows.append(row)
            audit["accepted_paraphrases_kept"] += 1
            continue

        ta = normalize_text(row.get("text_a", ""))
        tb = normalize_text(row.get("text_b", ""))
        words_a = ta.split()
        words_b = tb.split()
        unique_ratio_b = (len({w.casefold() for w in words_b}) / len(words_b)) if words_b else 0.0

        if (
            len(ta) < min_chars
            or len(tb) < min_chars
            or len(words_a) < min_words
            or len(words_b) < min_words
            or (len(words_b) >= 6 and unique_ratio_b < 0.30)
        ):
            row["webis_rejection_subtype"] = "spam_or_too_short"
            quarantined_rows.append(row)
            audit["quarantined_spam_or_short"] += 1
            continue

        wng = float(compute_word_ngram_similarity(ta, tb, n=2))
        is_exact = ta.casefold() == tb.casefold() or find_exact_match(
            ta, tb, min_substring_words=exact_span_words
        )["is_exact_match"]
        if is_exact or wng >= near_verbatim_word_ngram:
            row["webis_rejection_subtype"] = "near_verbatim_failed_attempt"
            quarantined_rows.append(row)
            audit["quarantined_near_verbatim"] += 1
            continue

        row["webis_rejection_subtype"] = "low_overlap_rejected"
        kept_rows.append(row)
        audit["rejected_low_overlap_kept"] += 1

    audit["final_kept_rows"] = len(kept_rows)
    audit["total_quarantined"] = len(quarantined_rows)
    return pd.DataFrame(kept_rows), pd.DataFrame(quarantined_rows), audit


def build_plagiarism_training_with_mrpc_hard_negatives(
    pan_df: pd.DataFrame,
    mrpc_df: pd.DataFrame,
    *,
    hard_negative_fraction: float = 0.25,
    max_word_ngram_for_negative: float = 0.55,
    max_tfidf_for_negative: float = 0.72,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Integrate validated MRPC `mrpc_non_paraphrase` hard negatives into plagiarism splits.

    Solves Weakness #3: Brings human-annotated same-event/different-fact MRPC negatives
    into the plagiarism training/evaluation pipeline with strict safeguards:
    - Preserves original provenance (`dataset_source="mrpc"`, `fine_label="mrpc_non_paraphrase_hard_negative"`,
      `metadata_json` records `original_task_type="paraphrase_identification"` and `is_plagiarism_label_source=false`).
    - Never uses MRPC `label=1` paraphrases as plagiarism.
    - Rejects any MRPC `label=0` row failing anti-contamination guards (exact span >= 8 words,
      word n-gram >= 0.55, TF-IDF >= 0.72).
    - Respects connected-component group boundaries and verifies **zero cross-split leakage**
      across `train/val/test`.

    Defaults to `hard_negative_fraction=0.25` (the measured precision/recall/FPR sweet spot).
    """
    if not (0.0 <= hard_negative_fraction <= 1.0):
        raise ValueError(f"hard_negative_fraction must lie in [0, 1], got {hard_negative_fraction}")

    from src.hard_negative_pipeline import (
        HardNegativeConfig,
        extract_mrpc_hard_negatives,
    )

    hn_cfg = HardNegativeConfig(
        max_word_ngram_for_negative=max_word_ngram_for_negative,
        max_tfidf_for_negative=max_tfidf_for_negative,
        random_state=random_state,
    )
    accepted_mrpc, rejected_mrpc = extract_mrpc_hard_negatives(mrpc_df, config=hn_cfg)

    pan_clean = pan_df.copy()
    if "split" not in pan_clean.columns or pan_clean["split"].isna().any():
        pan_clean = assign_connected_component_groups(pan_clean, "pan")
        pan_clean = split_by_group_stratified(pan_clean, random_state=random_state)

    if accepted_mrpc.empty or hard_negative_fraction == 0.0:
        out = enforce_standard_schema(pan_clean)
        leak = verify_no_leakage(out)
        return out, {
            "mrpc_candidates_accepted": int(len(accepted_mrpc)),
            "mrpc_candidates_rejected": int(len(rejected_mrpc)),
            "mrpc_added_total": 0,
            "leakage_checks": leak,
        }

    # Build MRPC connected components separately so MRPC groups stay atomic
    mrpc_rows: list[dict[str, Any]] = []
    for row in accepted_mrpc.itertuples(index=False):
        norm_a = str(row.text_a_norm)
        norm_b = str(row.text_b_norm)
        len_a_c = len(norm_a)
        len_b_c = len(norm_b)
        len_a_w = len(norm_a.split())
        len_b_w = len(norm_b.split())
        mrpc_rows.append(
            {
                "pair_id": str(row.pair_id),
                "dataset_source": "mrpc",
                "task_type": "plagiarism_detection",
                "label": 0,
                "label_name": "non_plagiarism",
                "fine_label": "mrpc_non_paraphrase_hard_negative",
                "text_a": str(row.text_a),
                "text_b": str(row.text_b),
                "text_a_norm": norm_a,
                "text_b_norm": norm_b,
                "source_doc_id": str(row.source_doc_id),
                "candidate_doc_id": str(row.candidate_doc_id),
                "source_offset": np.nan,
                "source_length": np.nan,
                "suspicious_offset": np.nan,
                "suspicious_length": np.nan,
                "source_language": "en",
                "candidate_language": "en",
                "obfuscation": "newswire_edit",
                "metadata_json": (
                    f'{{"original_task_type": "paraphrase_identification", '
                    f'"original_fine_label": "{row.original_fine_label}", '
                    f'"hard_negative_subtype": "{row.subtype}", '
                    f'"label_origin": "{row.label_origin}", '
                    f'"word_ngram_similarity": {float(row.word_ngram_similarity):.4f}, '
                    f'"tfidf_cosine_similarity": {float(row.tfidf_cosine_similarity):.4f}}}'
                ),
                "len_a_chars": len_a_c,
                "len_b_chars": len_b_c,
                "len_a_words": len_a_w,
                "len_b_words": len_b_w,
                "length_ratio": round(len_b_c / len_a_c, 4) if len_a_c > 0 else 0.0,
                "group_id": "",
                "split": "",
            }
        )

    mrpc_std = pd.DataFrame(mrpc_rows)
    mrpc_std = assign_connected_component_groups(mrpc_std, "mrpc_hn")

    # Sample up to hard_negative_fraction of PAN negatives by whole MRPC groups
    pan_neg_count = int((pan_clean["label"] == 0).sum())
    target_hn = int(round(pan_neg_count * hard_negative_fraction))
    rng = np.random.default_rng(random_state)
    all_groups = list(mrpc_std["group_id"].unique())
    rng.shuffle(all_groups)

    chosen_groups: list[str] = []
    running = 0
    grp_sizes = mrpc_std.groupby("group_id").size().to_dict()
    for gid in all_groups:
        if running >= target_hn and chosen_groups:
            break
        chosen_groups.append(gid)
        running += int(grp_sizes[gid])

    mrpc_selected = mrpc_std[mrpc_std["group_id"].isin(chosen_groups)].copy()
    mrpc_selected = split_by_group_stratified(
        mrpc_selected, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=random_state
    )

    combined = pd.concat(
        [enforce_standard_schema(pan_clean), enforce_standard_schema(mrpc_selected)],
        ignore_index=True,
    )
    # Final defense: re-verify zero cross-split leakage across combined dataframe
    leakage = verify_no_leakage(combined, check_doc_ids=True)
    if sum(leakage.values()) > 0:
        # Fallback: re-group and re-split jointly if any text happened to collide across corpora
        combined = assign_connected_component_groups(combined, "plag_hn")
        combined = split_by_group_stratified(combined, random_state=random_state)
        combined = enforce_standard_schema(combined)
        leakage = verify_no_leakage(combined, check_doc_ids=True)

    return combined, {
        "mrpc_candidates_accepted": int(len(accepted_mrpc)),
        "mrpc_candidates_rejected": int(len(rejected_mrpc)),
        "mrpc_added_total": int(len(mrpc_selected)),
        "mrpc_added_by_split": mrpc_selected["split"].value_counts().to_dict(),
        "total_combined_rows": int(len(combined)),
        "leakage_checks": leakage,
    }
