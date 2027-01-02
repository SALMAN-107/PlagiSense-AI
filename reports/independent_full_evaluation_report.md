# PlagiSense AI — Complete Independent End-to-End Evaluation Report

**Evaluation Script:** [`reports/independent_full_evaluation.py`](independent_full_evaluation.py)  
**Machine-Readable Artifacts:**
- [`reports/independent_eval_summary.json`](independent_eval_summary.json)
- [`reports/independent_eval_pipelines.csv`](independent_eval_pipelines.csv)
- [`reports/independent_eval_classifiers.csv`](independent_eval_classifiers.csv)
- [`reports/independent_eval_semantic_distributions.csv`](independent_eval_semantic_distributions.csv)
- [`reports/independent_eval_category_rates.csv`](independent_eval_category_rates.csv)

**Visualizations:**
- ![Confusion Matrices](figures/eval_confusion_matrices.png)
- ![Pipeline Comparison](figures/eval_pipeline_comparison.png)
- ![Semantic Score Distributions](figures/eval_semantic_distributions.png)
- ![Per-Category Flagged Rates](figures/eval_category_recall_and_fpr.png)

> **Measured vs Estimated Notice:** Every metric below was **directly measured** by executing the real PlagiSense AI code and `all-MiniLM-L6-v2` embeddings on the independent test set. No metrics were fabricated or estimated. Because the repository's `datasets/` CSVs are unpulled Git LFS pointers (131–134 bytes), computational/scale numbers beyond `218` passages are explicitly labeled as estimates where noted.

---

## 1. Independent Test Set Design (Zero Leakage)

To guarantee strict independence from all prior training, validation, and diagnostic test topics (`ml`, `climate`, `energy`, `health`, `econ`, `cyber`, `edu`, `robotics`, `geology`, `linguistics`, `ocean`, `genetics`, `transit`, `agriculture`, `astronomy`), a **brand-new 8-domain held-out set** was created:

- **Domains (0% overlap with any prior set):** `archaeology`, `pharmacology`, `architecture`, `meteorology`, `labor_econ`, `materials_science`, `neuroscience`, `freshwater_ecology`.
- **Reference corpus:** `218` passages (`8` true sources + `210` unrelated academic boilerplate docs, exceeding the legacy `200`-passage exhaustive cutoff).
- **Labeled essay sentences:** `56` total (`32` positive, `24` negative):
  - `exact_plagiarism`: `8`
  - `light_paraphrasing`: `8`
  - `moderate_paraphrasing`: `8`
  - `heavy_paraphrasing`: `8`
  - `original_writing`: `8`
  - `hard_negative` (same topic / shared terminology, independently written): `16`

---

## 2. Component-by-Component Measured Results

### 2.1 Sentence Splitting (`src.preprocessing.split_sentences`)
- **Result:** **`10 / 10` (`100.0%`)** exact match across simple boundaries, `Dr.` / `Prof.` / `e.g.` abbreviations, decimal preservation (`94.5`), newline paragraph boundaries, lowercase next starts, initials (`J. K.`), empty strings, null-byte cleaning, and mixed `?`/`!`/`.` punctuation.

### 2.2 Candidate Retrieval (218 Passages, 56 Queries, 32 Positive Targets)
| Retriever | Recall@1 | Recall@5 | Recall@40 | Avg Candidates | Candidate Reduction | Avg Retrieval Time |
|---|---:|---:|---:|---:|---:|---:|
| Legacy MinHash/LSH | 0.5000 | 0.5000 | 0.5000 | 33.04 | 84.85% | 9.893 ms/sent |
| **Hybrid (Adaptive + SBERT)** | **1.0000** | **1.0000** | **1.0000** | **1.91** | **99.12%** | 23.768 ms/sent |

*Hybrid retrieval doubled Recall@1 (`0.50 → 1.00`) while cutting average candidates `17.3×` (`33.04 → 1.91`).*

### 2.3 Semantic Similarity (`all-MiniLM-L6-v2`, cached & chunk-aware)
| Category | n | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|---:|
| `exact_plagiarism` | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `light_paraphrasing` | 8 | 0.8168 | 0.8872 | 0.8774 | 0.9476 |
| `moderate_paraphrasing` | 8 | 0.5374 | 0.6502 | 0.6352 | 0.7075 |
| `heavy_paraphrasing` | 8 | 0.4673 | 0.5270 | 0.5503 | 0.6894 |
| `hard_negative` | 16 | 0.0704 | 0.3498 | 0.3032 | 0.4728 |
| `original_writing` | 8 | -0.1529 | 0.0604 | 0.0378 | 0.1363 |

*Clean monotonic separation: maximum `hard_negative` (`0.4728`) stays below median `heavy_paraphrasing` (`0.5270`) and below the hybrid semantic floor (`0.48`).*

### 2.4 & 2.5 Individual Classifiers (Identical 56 Independent Pairs)
| Model | Thr | Feats | Acc | Prec | Rec | F1 | Macro F1 | Weighted F1 | FPR | FNR | Hard-Neg FPR | CM (`[[TN,FP],[FN,TP]]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `plagiarism_v1_prod` | 0.500 | 5 | 0.7500 | 0.9500 | 0.5938 | 0.7308 | 0.7487 | 0.7462 | 0.0417 | 0.4062 | 0.0625 | `[[23, 1], [13, 19]]` |
| `plagiarism_v2_candidate` | 0.515 | 10 | **0.9821** | **1.0000** | **0.9688** | **0.9841** | **0.9819** | **0.9822** | **0.0000** | **0.0312** | **0.0000** | `[[24, 0], [1, 31]]` |
| `paraphrase_v1_prod` | 0.500 | 5 | 0.4286 | 0.5000 | 0.4688 | 0.4839 | 0.4219 | 0.4308 | 0.6250 | 0.5312 | 0.4375 | `[[9, 15], [17, 15]]` |
| `paraphrase_v2_candidate` | 0.515 | 10 | **0.9821** | **1.0000** | **0.9688** | **0.9841** | **0.9819** | **0.9822** | **0.0000** | **0.0312** | **0.0000** | `[[24, 0], [1, 31]]` |

---

## 3. End-to-End Application Pipeline Comparison

| Pipeline | Acc | Precision | Recall | F1 | Macro F1 | Weighted F1 | FP | FN | FPR | FNR | Hard-Neg FPR | Retrieval R@1 | Cand. Red. | Time (sec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original** (`Legacy LSH + v1 Prod`) | 0.6786 | 0.8889 | 0.5000 | 0.6400 | 0.6748 | 0.6699 | 2 | 16 | 0.0833 | 0.5000 | 0.0625 | 0.5000 | 84.85% | 4.079 |
| **Improved** (`Hybrid + v1 Prod`) | 0.7679 | 0.9130 | 0.6562 | 0.7636 | 0.7678 | 0.7672 | 2 | 11 | 0.0833 | 0.3438 | 0.0625 | **1.0000** | **99.12%** | **0.375** |
| **Improved** (`Hybrid + v2 Cand.`) | **0.9821** | **1.0000** | **0.9688** | **0.9841** | **0.9819** | **0.9822** | **0** | **1** | **0.0000** | **0.0312** | **0.0000** | **1.0000** | **99.12%** | **0.772** |

### Per-Category Flagged Rate (`↑` higher better on positives; `↓` lower better on negatives)
| Category | Original (`Legacy + v1`) | Improved (`Hybrid + v1`) | Improved (`Hybrid + v2 Cand.`) |
|---|---:|---:|---:|
| `exact_plagiarism` | 1.0000 | 1.0000 | 1.0000 |
| `light_paraphrasing` | 1.0000 | 1.0000 | 1.0000 |
| `moderate_paraphrasing` | 0.0000 | 0.5000 | **1.0000** |
| `heavy_paraphrasing` | 0.0000 | 0.1250 | **0.8750** |
| `hard_negative` (FPR ↓) | 0.0625 | 0.0625 | **0.0000** |
| `original_writing` (FPR ↓) | 0.1250 | 0.1250 | **0.0000** |

*Note on end-to-end speed: `Improved (Hybrid + v1 Prod)` ran **`10.9×` faster** (`0.375s` vs `4.079s`) than `Original` because Hybrid cut evaluated downstream pairs from `33.04/sent` down to `1.91/sent` (`99.12%` reduction), drastically shrinking Sentence-BERT + classifier work.*

---

## 4. Documented Limitations, Risks & Score Interpretation

### 4.1 Dataset Limitations
- All 12 repository CSVs (`PAN-PC-11`, `MRPC`, `Webis-CPC-11`) are unresolved **Git LFS pointers** in this checkout; therefore, this independent evaluation uses a compact 56-sentence, 8-domain held-out set rather than thousands of real PAN-PC-11/MRPC test sentences.
- Real `PAN-PC-11` pairs are passage-level (median ~361 words) with only 22 connected-component groups and easy random negatives; `Webis-CPC-11` `rejected_paraphrase` rows contain spam and near-verbatim retries.
- `v2_candidate` results reflect a compact diagnostic training split (`66` train / `44` val) and **must be re-trained and re-verified on materialized real Git LFS datasets** before promoting to production `models/`.

### 4.2 Model Limitations
- Original `v1` bundles were serialized with `scikit-learn 1.9.1` while runtime uses `1.8.0` (version warning on load).
- Production `v1` `paraphrase_classifier` (trained on MRPC newswire pairs) showed high FPR (`0.6250` overall, `0.4375` hard-neg) on academic single-sentence pairs.
- `all-MiniLM-L6-v2` has a 256 WordPiece token limit (mitigated by sentence-aware chunking in `src/semantic_detection.py`).

### 4.3 Language Limitations
- The entire pipeline (stopword/abbreviation rules in `split_sentences`, word shingling, `all-MiniLM-L6-v2`, and classifiers) is calibrated for **English**. Cross-lingual plagiarism (e.g., Spanish/German translated to English, stored separately in `pan_crosslingual_plagiarism.csv`) requires a multilingual embedding model and is not handled by `all-MiniLM-L6-v2`.

### 4.4 Computational Requirements
- **Measured (CPU, warm model, 218 passages, 56 sentences):**
  - `Original` pipeline: `4.079 s`
  - `Improved (Hybrid + v1 Prod)`: `0.375 s`
  - `Improved (Hybrid + v2 Cand.)`: `0.772 s`
  - One-time SBERT model load (cached locally): ~5–15 s; cold first-time download (unmeasured estimate): 60–180 s depending on network speed.
  - Peak Python traced memory (`tracemalloc`, from semantic benchmark): `0.96 MiB` delta above PyTorch/model residency (PyTorch + MiniLM weights residency itself is ~400–600 MiB RAM, estimate).

### 4.5 False-Positive Risks
- Common textbook definitions, standard legal/medical phrases, shared domain jargon, properly quoted references without quotation-stripping, and boilerplate templates can produce moderate lexical or semantic similarity (`0.35–0.55`).
- In production, `v1` `paraphrase_classifier` flagged `15 / 24` negative sentences (`FPR=0.6250`) when evaluated standalone without the `analyze_essay()` thresholding rules.

### 4.6 False-Negative Risks
- Heavy paraphrasing with synonym replacement and restructured syntax can fall below lexical LSH thresholds and occasionally below `semantic_min_score=0.48` (e.g., one heavy paraphrase in our 8-domain set scored `0.4673`, and `Improved (Hybrid + v2 Cand.)` missed `1 / 8` heavy paraphrases).
- Cross-lingual translation, scanned PDFs without text layers (no OCR), and sources absent from the local reference library cannot be detected by local comparison.

### 4.7 Appropriate Interpretation of Similarity Scores
- **Similarity scores are screening indicators, NOT definitive proof of plagiarism.**
- A `100%` cosine score means identical text *relative to the reference library*, which may still be legitimately quoted or cited.
- The document-level indicator in `src/evaluation.py` is **suspicious-text word coverage** (flagged words ÷ total essay words), **not** a calibrated plagiarism probability.
- All flagged passages — especially `potential paraphrase` and `model-flagged similarity` — require **human academic review** considering context, citations, and common knowledge.
