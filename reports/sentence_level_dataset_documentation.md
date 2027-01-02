# PlagiSense AI — Sentence-Level Dataset Documentation

**Pipeline Version:** `1.0.0`  
**Modules & Scripts:**
- Reusable Pipeline: [`src/sentence_dataset_pipeline.py`](../src/sentence_dataset_pipeline.py)
- Reproducible CLI: [`scripts/prepare_sentence_dataset.py`](../scripts/prepare_sentence_dataset.py)
- Test Suite: [`tests/test_sentence_dataset_pipeline.py`](../tests/test_sentence_dataset_pipeline.py)
- Isolated Output Directory: `datasets/sentence_level/` (never overwrites `datasets/processed/`, `datasets/test/`, or `datasets/raw/`)

---

## 1. Problem Statement

The Streamlit application (`app.py`) and analysis pipeline (`src/integration.py`) segment uploaded essays and reference documents into **individual sentences** using `src.preprocessing.split_sentences`. However, inspection of the existing Module 1 dataset summary ([`reports/dataset_summary.csv`](dataset_summary.csv)) and documentation ([`reports/dataset_documentation.md`](dataset_documentation.md)) shows a granularity mismatch:

| Existing Corpus | Task | Median Words (`text_a` / `text_b`) | Mean Words (`text_a` / `text_b`) | Actual Unit | Total Clean Pairs | Unique Groups |
|---|---|---:|---:|---|---:|---:|
| **PAN-PC-11 (EN)** | `plagiarism_detection` | 361.5 / 359.0 | 938.62 / 865.44 | Multi-sentence / multi-paragraph passages | 9,558 | 22 |
| **Webis-CPC-11** | `paraphrase_identification` | 275.0 / 244.0 | 321.97 / 294.93 | Crowdsourced paragraphs | 7,347 | 3,920 |
| **MRPC** | `paraphrase_identification` | 19.0 / 19.0 | 18.94 / 18.89 | Single newswire sentences | 5,799 | 5,143 |

Additionally, `PAN-PC-11` has only **22 connected-component groups** across 9,558 pairs (`train=15, val=3, test=4`) because shared document IDs link many passages together. Training and evaluating classifiers at the sentence level requires extracting aligned, traceable single-sentence pairs while preserving strict source-level and document-level split isolation.

---

## 2. Original Dataset Inspection & Git LFS Version Provenance

Running `python scripts/prepare_sentence_dataset.py --inspect-only` against this workspace verified that **all 12 expected CSV files** are currently unresolved **Git LFS pointers** (131–134 bytes each), and `datasets/raw/` is not present:

| Dataset Key | Relative Path | Status | Expected Bytes | Git LFS `sha256` OID |
|---|---|---|---:|---|
| `plagiarism_train` | `processed/plagiarism_train.csv` | `lfs_pointer` | 134,511,468 | `0d5aa0a8bc2b50b22907a870b93ddfac189b588b102c617ebba17bb2ce095a65` |
| `plagiarism_val` | `processed/plagiarism_val.csv` | `lfs_pointer` | 32,651,768 | `8b4d8d4b11a821c842540a9c33701ac501a88daab1bf699e7a81d758d0e3d597` |
| `plagiarism_test` | `test/plagiarism_test.csv` | `lfs_pointer` | 33,147,886 | `b7d0d8154ba1747035e5bed66a0afbfd2d920e75a0665775f43f4bb432d86e41` |
| `mrpc_train` | `processed/mrpc_train.csv` | `lfs_pointer` | 3,293,510 | `14b16bff035648a428be71b464d94b37802c6cb51c01247a9176e86a87d0c4f` |
| `mrpc_val` | `processed/mrpc_val.csv` | `lfs_pointer` | 707,174 | `f6c72162b3d80a8a7a994453a6f8bc744a6b4dc06908cf1e9f929d0280a95289` |
| `mrpc_test` | `test/mrpc_test.csv` | `lfs_pointer` | 705,450 | `a42cb75585eaefbdd4f8ee2de1fc972d3e7e4cfac4ceb56dc591a500ed0383cf` |
| `webis_cpc11_train` | `processed/webis_cpc11_train.csv` | `lfs_pointer` | 38,311,409 | `4127b01c1718a9b181ca3601d3102c39301733fff65a3987cd2adf2b62903dec` |
| `webis_cpc11_val` | `processed/webis_cpc11_val.csv` | `lfs_pointer` | 8,359,632 | `c427263e416745bd3381031de41c8167389701d570cb60e47cb455bf82b1c8c7` |
| `webis_cpc11_test` | `test/webis_cpc11_test.csv` | `lfs_pointer` | 8,348,138 | `5b1195cc2b09cdae0036538c360d75753c9d951419c351b304a84fbcf393edd0` |
| `paraphrase_train` | `processed/paraphrase_train.csv` | `lfs_pointer` | 41,604,587 | `5a37c8aa66964af8de72a9a23750a0dad7f664387ea9adade3e876521d69ffdd` |
| `paraphrase_val` | `processed/paraphrase_val.csv` | `lfs_pointer` | 9,066,474 | `a130c518eef7a86c9ba2ac2911895a716ff94e5836a04c74f97fc9a769c44246` |
| `paraphrase_test` | `test/paraphrase_test.csv` | `lfs_pointer` | 9,053,256 | `fe02e90009586abbf3e843b5337c315aaa3552ad2b8061f941345de582e9e67c` |

> **Data Integrity Policy:** Because the actual Git LFS payloads are not present in this checkout, no synthetic sentence-level dataset was written to `datasets/sentence_level/` and no ground-truth labels were invented. Restore the real datasets via `git lfs install && git lfs pull` and run the CLI below to generate the materialized sentence-level splits, statistics, class distributions, and leakage report.

From [`reports/dataset_documentation.md`](dataset_documentation.md), the **parent-passage** PAN-PC-11 positive fine-label counts are:
- `artificial_none`: 135 passages
- `artificial_low`: 2,129 passages
- `simulated`: 478 passages
- `artificial_high`: 2,037 passages
- Non-plagiarism negatives: 4,779 passages (`2,389` clean suspicious docs + `2,390` non-overlapping spans)
- MRPC non-paraphrase (`label=0`): 1,901 pairs (sentence-level)
- MRPC paraphrase (`label=1`): 3,898 pairs (clean; sentence-level)

*(Actual post-alignment sentence-level row counts can only be computed after pulling the LFS CSV files.)*

---

## 3. Labeling Methodology (No Invented Ground Truth)

`map_source_to_category()` in [`src/sentence_dataset_pipeline.py`](../src/sentence_dataset_pipeline.py) maps original source annotations to the 6 target categories while preserving all original fields (`original_label`, `original_label_name`, `original_fine_label`, `original_task_type`, `obfuscation`, `dataset_source`):

| Target Category | Source Dataset | Original `fine_label` / `label` | `is_plagiarism` | `label_origin` | `review_required` | Rationale |
|---|---|---|---:|---|---|---|
| `exact_plagiarism` | `pan_pc_11` | `artificial_none` (`label=1`) | `1` | `direct_source_annotation` | `False` | Verbatim copied text confirmed by XML offsets |
| `light_paraphrasing` | `pan_pc_11` | `artificial_low` (`label=1`) | `1` | `direct_source_annotation` | `False` | Low artificial obfuscation |
| `moderate_paraphrasing` | `pan_pc_11` | `simulated` (`label=1`) | `1` | `direct_source_annotation_tier_mapped` | `True` | Human-simulated obfuscation; raw XML has no low/mod/high sub-tier so flagged for review |
| `heavy_paraphrasing` | `pan_pc_11` | `artificial_high` (`label=1`) | `1` | `direct_source_annotation` | `False` | High artificial obfuscation |
| `original_writing` | `pan_pc_11` | `negative_clean_doc` / `negative_nonoverlap_span` (`label=0`) | `0` | `direct_source_annotation` | `False` | Verified non-plagiarized source/candidate spans |
| `semantically_related_independent` | `mrpc` | `mrpc_non_paraphrase` (`label=0`) | `0` | `direct_source_annotation` | `False` | Newswire sentence pairs from the same news cluster judged non-equivalent by human annotators |

### Explicitly Excluded / Optional Categories

- **Webis-CPC-11 `rejected_paraphrase` (`label=0`):** **Always excluded** into `sentence_excluded_review.csv` (`exclusion_reason="ambiguous_rejected_paraphrase"`). Raw Webis `No` rows mix spam/empty retries with near-verbatim copies, so assigning them to `original_writing` or `semantically_related_independent` would invent misleading labels.
- **MRPC `mrpc_paraphrase` (`label=1`) & Webis-CPC-11 `accepted_paraphrase` (`label=1`):** Excluded by default because neither corpus includes a rewrite-severity tier. When explicitly opted in (`--include-paraphrase-corpora` / `--include-webis-accepted`), they map to `moderate_paraphrasing` with **`is_plagiarism=0`**, `label_origin="paraphrase_corpus_not_plagiarism"`, and `review_required=True` so paraphrases are **never** labeled as plagiarism.

---

## 4. Sentence Alignment, Cleaning & Deduplication Steps

1. **Sentence Segmentation:** Uses `src.preprocessing.split_sentences` (the exact prediction unit of `app.py` and `src/integration.py`).
2. **Quality Bounds:** Keeps sentences with `len(norm) >= 20` characters and `4 <= words <= 120` (configurable).
3. **Native Sentence Preservation:** Single-sentence pairs (e.g., MRPC) pass through directly (`alignment_method="native_sentence_pair"`).
4. **Mutual Best-Match Alignment for Positive Multi-Sentence Passages:**
   - Computes pairwise lexical similarity (`0.55 * word_jaccard + 0.45 * char_4gram_jaccard`, with exact normalized matches scored `1.0`) plus optional semantic reinforcement for `moderate_paraphrasing` and `heavy_paraphrasing`.
   - Requires **mutual best match** (prevents one-to-many hallucinated alignments) and category-specific minimum thresholds:
     - `exact_plagiarism`: `>= 0.90`
     - `light_paraphrasing`: `>= 0.35`
     - `moderate_paraphrasing`: `>= 0.22`
     - `heavy_paraphrasing`: `>= 0.15`
   - Unaligned sentences and passages with zero surviving aligned pairs are logged in `sentence_excluded_review.csv` instead of forcing noisy pairs.
5. **Negative Sentence Sampling (`original_writing`):** Deterministically samples up to `max_sentences_per_passage` (default `5`) distinct sentence pairs from verified non-plagiarized passages, dropping any accidentally identical boilerplate sentence pairs.
6. **Deduplication & Conflict Removal:** Removes:
   - Any symmetric sentence pair assigned conflicting categories (both rows dropped and counted in `conflicting_label_rows_removed`).
   - Exact directed duplicates `(text_a_norm, text_b_norm)`.
   - Reversed symmetric duplicates `(text_b_norm, text_a_norm)`.

---

## 5. Leakage Prevention & Split Strategy

`assign_source_groups()` builds an undirected Union-Find connected-component graph linking sentence pairs sharing any of:
- `source_doc_id` or `candidate_doc_id` (cross-checked in a unified document ID namespace)
- `parent_pair_id`
- `parent_group_id` (preserving original Module 1 component boundaries)
- `text_a_norm` SHA-1 or `text_b_norm` SHA-1

`split_sentence_dataset_stratified()` allocates entire connected components to `train` (`70%`), `val` (`15%`), and `test` (`15%`) while jointly optimizing total split size and per-category class balance across all 6 target categories.

`verify_sentence_dataset_leakage()` verifies **zero** cross-split overlap across all 8 checks:
1. `group_id_cross_split_overlap`
2. `parent_pair_id_cross_split_overlap`
3. `parent_group_id_cross_split_overlap`
4. `doc_id_cross_split_overlap` (`source_doc_id` ∪ `candidate_doc_id`)
5. `text_a_norm_cross_split_overlap`
6. `text_b_norm_cross_split_overlap`
7. `exact_pair_cross_split_overlap`
8. `symmetric_pair_cross_split_overlap`

---

## 6. Output Schema & Generated Artifacts

Running the pipeline writes exclusively to `datasets/sentence_level/` (protected-dir guard blocks writing into `datasets/processed/`, `datasets/test/`, or `datasets/raw/`):

- `sentence_train.csv`, `sentence_val.csv`, `sentence_test.csv` (34 columns in `SENTENCE_DATASET_COLUMNS`)
- `sentence_excluded_review.csv` (excluded/unaligned/ambiguous parent rows with `exclusion_reason` and `review_required`)
- `sentence_class_distribution.csv` (counts and percentages overall and per split for all 6 categories)
- `sentence_leakage_report.json` (all 8 overlap metrics + `total_leakage_violations`)
- `sentence_dataset_stats.json` (pipeline version, UTC timestamp, config, source file SHA-256 provenance, alignment audit, exclusion counts, dedup audit, split counts, unique groups, leakage checks)

---

## 7. Reproducible Commands

```powershell
# 1. Restore real Git LFS datasets (required in fresh/ZIP checkouts)
git lfs install
git lfs pull

# 2. Inspect source datasets and verify zero unresolved LFS pointers
python scripts/prepare_sentence_dataset.py --inspect-only

# 3. Build sentence-level train/val/test sets and reports
python scripts/prepare_sentence_dataset.py --output-dir datasets/sentence_level --seed 42

# 4. Run pipeline unit & integrity tests
python -m unittest tests/test_sentence_dataset_pipeline.py -v
```
