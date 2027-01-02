# PlagiSense AI — Hard-Negative Training Data & Evaluation Report

**Pipeline Version:** `1.0.0`  
**Modules & Scripts:**
- Hard-Negative Pipeline: [`src/hard_negative_pipeline.py`](../src/hard_negative_pipeline.py)
- Reproducible CLI: [`scripts/prepare_hard_negatives.py`](../scripts/prepare_hard_negatives.py)
- Controlled Evaluation Script: [`reports/evaluate_hard_negatives.py`](evaluate_hard_negatives.py)
- Test Suite: [`tests/test_hard_negative_pipeline.py`](../tests/test_hard_negative_pipeline.py)
- Saved Evaluation CSVs:
  - [`reports/hard_negative_evaluation_summary.csv`](hard_negative_evaluation_summary.csv)
  - [`reports/hard_negative_evaluation_by_subtype.csv`](hard_negative_evaluation_by_subtype.csv)
  - [`reports/hard_negative_ratio_sweep.csv`](hard_negative_ratio_sweep.csv)

> **Safety Guarantee:** No Internet Search modules, existing datasets (`datasets/processed/`, `datasets/test/`), or production models (`models/*.joblib`) were modified or overwritten.

---

## 1. Inspection Findings: Weaknesses in Current Negative Examples

Auditing [`src/dataset_pipeline.py`](../src/dataset_pipeline.py) and [`reports/module4_model_comparison.csv`](module4_model_comparison.csv) revealed three concrete weaknesses:

1. **PAN-PC-11 negatives are unrealistically easy (`src/dataset_pipeline.py`, lines 575–625):**
   - `negative_clean_doc` (`2,389` pairs) and `negative_nonoverlap_span` (`2,390` pairs) are sampled by uniform random pairing (`rng.integers`) across unrelated documents/offsets inside each pool.
   - Because random pairs rarely share topic, terminology, or meaning, the production `plagiarism_classifier` achieves `test_fp=6 / 350` (`1.71%` FPR, `ROC-AUC=0.9976`) on PAN-PC-11 test pairs — hiding poor discrimination on semantically related independent academic writing.
2. **Webis-CPC-11 `rejected_paraphrase` rows (`label=0`, `3,281` clean rows) are unreliable as negatives (`src/dataset_pipeline.py`, line 685):**
   - Rejected Mechanical Turk attempts mix spam/blank retries with **near-verbatim copies** where workers failed to paraphrase. Using them as plagiarism negatives risks poisoning the model against detecting copied text.
3. **MRPC `mrpc_non_paraphrase` hard negatives (`label=0`, `1,901` rows) are unused by the plagiarism classifier (`src/dataset_pipeline.py`, line 752):**
   - Those pairs are human-annotated same-event/different-fact sentences. On MRPC test data, the MRPC-trained `paraphrase_classifier` SVM produces **`test_fp=112 / 285` (`39.30%` FPR)** — demonstrating how difficult semantically related negatives are without targeted calibration.

---

## 2. Taxonomy & Transparent Provenance Rules

### Hard-Negative Categories (`HARD_NEGATIVE_TYPES`)

| Hard-Negative Subtype | Description | Primary Real-Data Origin | `label_origin` | `review_required` |
|---|---|---|---|---|
| `same_topic_different_facts` | Same subject/event, expressing distinct facts or claims | MRPC `label=0` (`mrpc_non_paraphrase`) | `direct_human_annotation_mrpc` | `False` |
| `shared_academic_terminology` | Academic sentences sharing domain terms without copying structure/claims | Mined from verified non-plagiarized PAN-PC-11 pool (`word_ngram >= 0.08`) | `mined_from_verified_non_plagiarized_pool` | `True` |
| `generic_textbook_definition` | Standard field definitions / common-knowledge phrasing independently stated | Curated human-verified / spot-checked textbook pairs (never unverified auto-label) | Requires explicit human verification | `True` |
| `similar_vocabulary_different_meaning` | Overlapping words applied in distinct senses/contexts | Curated human-verified / lexical-contrast review pool | Requires explicit human verification | `True` |
| `related_concepts_not_copied` | Closely connected ideas written independently | Mined from verified non-plagiarized PAN-PC-11 pool (`tfidf >= 0.18`) | `mined_from_verified_non_plagiarized_pool` | `True` |
| `high_semantic_independent` | Independently written passages with high SBERT cosine (`>= 0.55`) | MRPC `label=0` or verified non-plagiarized pool with SBERT filter | `direct_human_annotation_mrpc` or `mined_from_verified_non_plagiarized_pool` | `False` (MRPC) / `True` (mined) |

### Positive Categories (`POSITIVE_TYPES`)

| Positive Subtype | Primary Real-Data Origin |
|---|---|
| `exact_copy` | PAN-PC-11 `artificial_none` (`label=1`) |
| `light_paraphrase` | PAN-PC-11 `artificial_low` (`label=1`) |
| `moderate_paraphrase` | PAN-PC-11 `simulated` (`label=1`, tier-mapped) |
| `heavy_paraphrase` | PAN-PC-11 `artificial_high` (`label=1`) |

### Anti-Contamination & Labeling Guardrails (`validate_hard_negative_pair`)

Every candidate negative is automatically rejected (and logged to `hard_negatives_rejected_audit.csv`) if it violates any of:
- Length `< 20` characters or `< 4` words.
- Identical normalized text.
- Shared contiguous exact span of `>= 8` words (`find_exact_match`).
- `word_ngram_similarity >= 0.55` (aligned with `src/integration.py`).
- `tfidf_cosine_similarity >= 0.72` (aligned with `src/integration.py`).

### Leakage Prevention

- Mining partitions sentences by `pool_id` so documents from different split pools are never paired.
- `excluded_doc_pairs` forbids pairing any `(source_doc_id, candidate_doc_id)` that ever appeared as a positive plagiarism pair.
- `assign_and_split_hard_negative_dataset()` links pairs via Union-Find connected components across `source_doc_id`, `candidate_doc_id`, `parent_pair_id`, `parent_group_id`, `text_a_norm`, and `text_b_norm`, balances all subtypes across `train/val/test`, and verifies `total_leakage_violations == 0`.
- Protected-directory guard refuses writes into `datasets/raw/`, `datasets/processed/`, `datasets/test/`, or `models/`.

---

## 3. Controlled Evaluation Results (In-Memory Only)

Because the repository's `datasets/` CSVs are unpulled Git LFS pointers (131–134 bytes each), evaluation used a **12-topic disjoint diagnostic suite** (7 train topics = `77` pairs [`28` pos, `7` easy neg, `42` hard neg]; 5 held-out test topics = `55` pairs [`20` pos, `5` easy neg, `30` hard neg]) with **zero** topic/document/text overlap between train and test, real `all-MiniLM-L6-v2` embeddings, and `0/72` hard-negative contamination rejections.

### Production vs Easy-Negatives-Only vs Hard-Negative-Augmented

| Model | Regime | Precision | Recall | F1 | ROC-AUC | Overall FPR | Hard-Neg FP / 30 | Hard-Neg FPR | Easy-Neg FP / 5 | Pos TP / 20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `production_logreg_frozen` | `production_bundle` (read-only) | 0.7778 | 0.7000 | 0.7368 | 0.9314 | 0.1143 | 4 / 30 | 0.1333 | 0 / 5 | 14 / 20 |
| `logistic_regression` | `easy_negatives_only` | 0.5882 | **1.0000** | 0.7407 | 0.9871 | 0.4000 | 14 / 30 | 0.4667 | 0 / 5 | 20 / 20 |
| **`logistic_regression`** | **`hard_negative_augmented`** | **0.7917** | **0.9500** | **0.8636** | 0.9843 | **0.1429** | **5 / 30** | **0.1667** | 0 / 5 | 19 / 20 |
| `random_forest` | `easy_negatives_only` | 0.5000 | **1.0000** | 0.6667 | 0.9500 | 0.5714 | 20 / 30 | 0.6667 | 0 / 5 | 20 / 20 |
| **`random_forest`** | **`hard_negative_augmented`** | **0.7917** | **0.9500** | **0.8636** | **0.9757** | **0.1429** | **5 / 30** | **0.1667** | 0 / 5 | 19 / 20 |
| `svm` | `easy_negatives_only` | 0.4762 | **1.0000** | 0.6452 | 0.9786 | 0.6286 | 22 / 30 | 0.7333 | 0 / 5 | 20 / 20 |
| **`svm`** | **`hard_negative_augmented`** | **0.7917** | **0.9500** | **0.8636** | **0.9857** | **0.1429** | **5 / 30** | **0.1667** | 0 / 5 | 19 / 20 |

### Logistic Regression Per-Subtype Breakdown (Recall on Positives / FPR on Negatives)

| Subtype | Role | Easy-Only Rate | Hard-Neg-Augmented Rate | Change | Mean SBERT | Mean TF-IDF |
|---|---|---:|---:|---:|---:|---:|
| `exact_copy` | positive | 1.00 | 1.00 | `0.00` | 1.0000 | 1.0000 |
| `light_paraphrase` | positive | 1.00 | 1.00 | `0.00` | 0.9145 | 0.7403 |
| `moderate_paraphrase` | positive | 1.00 | 1.00 | `0.00` | 0.6976 | 0.0896 |
| `heavy_paraphrase` | positive | 1.00 | 0.80 | `-0.20` (1/5) | 0.5796 | 0.1585 |
| `easy_unrelated` | easy_neg | 0.00 | 0.00 | `0.00` | 0.0383 | 0.0110 |
| `generic_textbook_definition` | hard_neg | 0.40 | **0.20** | `-0.20` | 0.3391 | 0.0000 |
| `high_semantic_independent` | hard_neg | 0.80 | **0.40** | `-0.40` | 0.4433 | 0.0000 |
| `related_concepts_not_copied` | hard_neg | 0.20 | **0.00** | `-0.20` | 0.2529 | 0.0896 |
| `same_topic_different_facts` | hard_neg | 0.20 | **0.00** | `-0.20` | 0.2340 | 0.0910 |
| `shared_academic_terminology` | hard_neg | 0.60 | **0.00** | `-0.60` | 0.2957 | 0.0560 |
| `similar_vocabulary_different_meaning` | hard_neg | 0.60 | **0.40** | `-0.20` | 0.4245 | 0.3288 |

### Hard-Negative Ratio Sweep (Logistic Regression)

| Hard-Neg Fraction | Train Hard Negs | Precision | Recall | F1 | ROC-AUC | Hard-Neg FP / 30 | Hard-Neg FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | 0 | 0.5882 | 1.0000 | 0.7407 | 0.9871 | 14 / 30 | 0.4667 |
| **`0.25`** | **10** | **0.8000** | **1.0000** | **0.8889** | **0.9871** | **5 / 30** | **0.1667** |
| `0.50` | 21 | 0.7917 | 0.9500 | 0.8636 | 0.9871 | 5 / 30 | 0.1667 |
| `0.75` | 32 | 0.7917 | 0.9500 | 0.8636 | 0.9871 | 5 / 30 | 0.1667 |
| `1.00` | 42 | 0.7917 | 0.9500 | 0.8636 | 0.9843 | 5 / 30 | 0.1667 |

### Interpretation & Limitations

- Across all three model families on this held-out topic-disjoint suite, adding hard negatives cut hard-negative FPR by **64%–77%** (`14–22` → `5` false positives out of 30) and increased F1 by **`+0.123` to `+0.218`** with only a small recall trade-off (`1.00` → `0.95`, 1 of 5 heavy paraphrases missed; **exact, light, and moderate recall remained `1.00`**).
- The ratio sweep shows a clear sweet spot around **`25%` hard-negative mixing** (`0.8889` F1, `1.00` Recall, `0.1667` Hard-Neg FPR) — adding excess hard negatives gave no further FPR gain while sacrificing 1 heavy paraphrase.
- The **frozen production `plagiarism_classifier`** scored `0.70` Recall (`14/20`) and `0.1333` Hard-Neg FPR (`4/30`) on the same sentence-level suite, reflecting the passage-to-sentence domain shift discussed in [`reports/sentence_level_dataset_documentation.md`](sentence_level_dataset_documentation.md).
- **Important caveat:** These evaluation metrics were measured on a compact 132-pair topic-disjoint diagnostic suite (`55` held-out test pairs). Re-run this exact pipeline against the full materialized PAN-PC-11 + MRPC corpora after pulling Git LFS before updating any production model.

---

## 4. Reproducible Commands

```powershell
# 1. Pull real Git LFS datasets (required to mine PAN-PC-11 & extract MRPC negatives)
git lfs install
git lfs pull

# 2. Curate validated hard negatives into datasets/hard_negatives/ (never overwrites datasets/ or models/)
python scripts/prepare_hard_negatives.py --output-dir datasets/hard_negatives --seed 42

# 3. Run unit & data-integrity tests
python -m unittest tests/test_hard_negative_pipeline.py -v

# 4. Run the controlled in-memory FPR vs Recall evaluation
python reports/evaluate_hard_negatives.py
```
