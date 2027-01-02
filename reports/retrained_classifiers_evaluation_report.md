# PlagiSense AI — Classifier Retraining & Independent Evaluation Report

**Candidate Version:** `2.0.0-candidate`  
**Random Seed:** `42`  
**Runtime scikit-learn:** `1.8.0` (original production bundles were serialized with `1.9.1`)  
**Production Models Status:** **UNCHANGED** — original bundles preserved verbatim and checksummed in `models/backups/v1_original/` (`10` files + `backup_manifest.json`). Candidate models saved separately in `models/candidates/v2/`.

---

## 1. Pre-Training Audit

### Existing Production Models (`models/`)
| Model | Algorithm | Features | Hyperparameters | Cutoff | Saved `sklearn` |
|---|---|---|---|---:|---|
| `plagiarism_classifier` | `LogisticRegression` (`StandardScaler`) | 5 raw similarity features | `C=1.0, max_iter=1000, class_weight='balanced'` | `0.50` | `1.9.1` |
| `paraphrase_classifier` | `CalibratedClassifierCV(SVC)` (`StandardScaler`) | 5 raw similarity features | `C=1.0, gamma='scale', cv=3, class_weight='balanced'` | `0.50` | `1.9.1` |

Both bundles use `all-MiniLM-L6-v2` (384 dims) and `TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True)`.

### Dataset, Quality & Leakage Checks
- All 12 CSV files in `datasets/processed/` and `datasets/test/` remain **unpulled Git LFS pointer files** (131–134 bytes each). Running `python scripts/retrain_classifiers.py --mode real` cleanly exits with code `2` and instructs `git lfs install && git lfs pull`.
- To validate the complete retraining pipeline end-to-end without inventing real dataset rows or overwriting production models, `--mode diagnostic` executed on a **15-topic strictly disjoint sentence-level suite**:
  - **Train:** `6` topics = `66` pairs (`24` pos, `6` easy neg, `36` hard neg)
  - **Val:** `4` topics = `44` pairs (`16` pos, `4` easy neg, `24` hard neg)
  - **Independent Test:** `5` topics = `55` pairs (`20` pos, `5` easy neg, `30` hard neg)
  - **Leakage Checks:** `group_overlap = 0`, `text_overlap = 0` across `train / val / test`.
  - **Hard-Negative Contamination Audit:** `1 / 90` rejected (from the added diagnostic validation topic pool).

---

## 2. Feature Engineering & Validation-Only Tuning

### Engineered Features (`ENGINEERED_FEATURE_COLUMNS`, 10 features)
1–5. Original base features: `tfidf_cosine_similarity`, `word_ngram_similarity`, `char_ngram_similarity`, `sbert_similarity`, `exact_match_indicator`
6. `semantic_minus_word_gap` = `sbert_similarity - word_ngram_similarity`
7. `lexical_mean` = `(tfidf + word_ngram + char_ngram) / 3`
8. `lexical_max` = `max(tfidf, word_ngram, char_ngram)`
9. `semantic_x_lexical` = `sbert_similarity * lexical_mean`
10. `length_ratio_min` = `min(words_a, words_b) / max(words_a, words_b, 1)`

### Validation-Only Selection Criteria (No Test Peeking)
- Searched `LogisticRegression` (`C in {0.1, 0.3, 1.0, 3.0, 10.0}`), `RandomForestClassifier` (`max_depth in {4, 8, None}`, `min_samples_leaf in {1, 2, 4}`), and `CalibratedClassifierCV(SVC)` (`C in {0.3, 1.0, 3.0, 10.0}`, `gamma in {'scale', 'auto'}`).
- Threshold grid `[0.10, 0.90]` (step `0.005`) tuned **strictly on validation probabilities**.
- Selected winning model & threshold maximizing **validation `macro_f1`** (balancing precision and recall across both classes — not accuracy alone).
- **Selected winner (both tasks on validation):** `svm` (`C=3.0, gamma='scale', class_weight='balanced'`), val-tuned threshold = **`0.515`**, val `macro_f1 = 0.8788`, val `F1 = 0.8485`, val `ROC-AUC = 0.9353`, val `FPR = 0.1071`, val `FNR = 0.1250`.

---

## 3. Head-to-Head Independent Test Comparison (`n = 55`, Disjoint Held-Out Topics)

Both original `v1_original_prod` models and new `v2_candidate` models were evaluated on the **exact same independent test pairs** (`35` negatives [`5` easy, `30` hard], `20` positives across exact/light/moderate/heavy paraphrasing):

| Classifier | Version | Model | Thr | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC | FPR | FNR | Hard-Neg FPR | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `plagiarism_classifier` | `v1_original_prod` | `logistic_regression` | `0.500` | 0.8182 | 0.7778 | 0.7000 | 0.7368 | 0.7990 | 0.9314 | 0.1143 | 0.3000 | 0.1333 | `[[31, 4], [6, 14]]` |
| `plagiarism_classifier` | `v2_candidate_thr_0.50` | `svm` | `0.500` | **0.9091** | **0.8261** | **0.9500** | **0.8837** | **0.9045** | **0.9914** | 0.1143 | **0.0500** | 0.1333 | `[[31, 4], [1, 19]]` |
| `plagiarism_classifier` | `v2_candidate_val_tuned` | `svm` | `0.515` | **0.9091** | **0.8261** | **0.9500** | **0.8837** | **0.9045** | **0.9914** | 0.1143 | **0.0500** | 0.1333 | `[[31, 4], [1, 19]]` |
| `paraphrase_classifier` | `v1_original_prod` | `svm` | `0.500` | 0.5273 | 0.3846 | 0.5000 | 0.4348 | 0.5143 | 0.6257 | 0.4571 | 0.5000 | 0.3667 | `[[19, 16], [10, 10]]` |
| `paraphrase_classifier` | `v2_candidate_thr_0.50` | `svm` | `0.500` | **0.9091** | **0.8261** | **0.9500** | **0.8837** | **0.9045** | **0.9914** | **0.1143** | **0.0500** | **0.1333** | `[[31, 4], [1, 19]]` |
| `paraphrase_classifier` | `v2_candidate_val_tuned` | `svm` | `0.515` | **0.9091** | **0.8261** | **0.9500** | **0.8837** | **0.9045** | **0.9914** | **0.1143** | **0.0500** | **0.1333** | `[[31, 4], [1, 19]]` |

### Key Deltas (Candidate v2 vs Original v1 on Identical Test Data)
- **`plagiarism_classifier`:** Macro F1 **`+0.1055`** (`0.7990 → 0.9045`), F1 **`+0.1469`** (`0.7368 → 0.8837`), Recall **`+0.2500`** (`0.70 → 0.95`), FNR cut **`6×`** (`0.30 → 0.05`), ROC-AUC **`+0.0600`** (`0.9314 → 0.9914`), FPR held flat at `0.1143`.
- **`paraphrase_classifier`:** Macro F1 **`+0.3902`** (`0.5143 → 0.9045`), F1 **`+0.4489`** (`0.4348 → 0.8837`), Precision **`+0.4415`**, Recall **`+0.4500`**, FPR cut **`4×`** (`0.4571 → 0.1143`), Hard-Neg FPR cut **`2.75×`** (`0.3667 → 0.1333`), FNR cut **`10×`** (`0.50 → 0.05`), ROC-AUC **`+0.3657`** (`0.6257 → 0.9914`).

---

## 4. Promotion Decision: DO NOT Replace Production Models Yet

Even though candidate v2 substantially outperformed original v1 on the 55-pair disjoint diagnostic test set, **production models in `models/` were intentionally NOT replaced**, because:
1. All 12 real corpus CSVs (`PAN-PC-11`, `MRPC`, `Webis-CPC-11`) are unpulled Git LFS pointers in this checkout.
2. In diagnostic mode both tasks trained on the same 165-pair topic-disjoint suite — before promoting real production models, `plagiarism_classifier` must be trained on materialized **PAN-PC-11 (+ validated MRPC hard negatives)** and `paraphrase_classifier` on materialized **MRPC** (keeping task separation intact!).
3. The candidate bundles in `models/candidates/v2/` also eliminate the `sklearn 1.9.1 → 1.8.0` version warning once retrained in the target runtime.

---

## 5. Artifacts & Reproducible Commands

- **Backup:** `models/backups/v1_original/` (`10` files + `backup_manifest.json` with SHA-256 checksums)
- **Candidates:** `models/candidates/v2/` (`plagiarism_classifier_*`, `paraphrase_classifier_*`, `*_val_leaderboard.csv`)
- **Reports:**
  - [`reports/retrained_classifiers_comparison.csv`](retrained_classifiers_comparison.csv)
  - [`reports/retrained_classifiers_details.json`](retrained_classifiers_details.json)
- **Code & Tests:**
  - [`src/model_training.py`](../src/model_training.py)
  - [`scripts/retrain_classifiers.py`](../scripts/retrain_classifiers.py)
  - [`tests/test_model_training.py`](../tests/test_model_training.py)

```powershell
# 1. Verify tests & real-mode LFS protection
python -m unittest tests/test_model_training.py -v
python scripts/retrain_classifiers.py --mode real

# 2. Reproduce diagnostic benchmark & candidate v2 build
python scripts/retrain_classifiers.py --mode diagnostic --seed 42

# 3. After pulling real Git LFS datasets, retrain on materialized corpora:
git lfs install
git lfs pull
python scripts/retrain_classifiers.py --mode real --candidate-dir models/candidates/v2_real --seed 42
```
