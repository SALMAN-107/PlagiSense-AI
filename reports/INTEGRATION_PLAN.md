# PlagiSense AI — System Integration Audit & Plan

## 1. Inventory of Existing Modules

| Module | Files | Status Before Integration | Key Interfaces |
|---|---|---|---|
| **Module 1** (Datasets) | `src/dataset_pipeline.py`, `datasets/processed/*`, `datasets/test/*` | Complete & tested (`4/4` tests) | `STANDARD_PAIR_COLUMNS`, `normalize_text`, CSV splits (`plagiarism_*.csv`, `paraphrase_*.csv`, `mrpc_*.csv`, `webis_cpc11_*.csv`) |
| **Module 2** (Extraction, Preprocessing, Traditional Similarity) | `src/extraction.py`, `src/preprocessing.py`, `src/exact_matching.py`, `src/similarity.py` | Complete & wired | `validate_upload`, `extract_text`, `clean_text`, `split_sentences`, `preprocess_text`, `find_exact_match`, `calculate_similarity_features` |
| **Module 3** (MinHash & LSH) | `src/minhash_lsh.py` | Complete & tested (`7/7` tests) | `generate_shingles`, `generate_minhash`, `build_lsh_index`, `retrieve_candidates` |
| **Module 4** (SBERT & ML Classification) | `src/semantic_detection.py`, `src/classifier.py`, `models/*` | Complete & trained (`4/4` tests) | `generate_embeddings`, `calculate_semantic_similarity`, `extract_pair_features`, `load_model_bundle`, `predict_similarity_type` |
| **Module 5** (Database, Reports, Streamlit App) | `database/database.py`, `reports/report_generator.py`, `src/evaluation.py`, `src/integration.py`, `app.py` | Implemented with integration gaps | `initialize_database`, `save_reference_document`, `get_reference_documents`, `analyze_essay`, `summarize_analysis`, `generate_html_report`, `generate_pdf_report` |

---

## 2. Identified Issues: Duplicates, Interface Mismatches, and Gaps

1. **Duplicate SBERT Computation in `src/integration.py`:**
   - When both `plagiarism_classifier` (PAN TF-IDF vectorizer) and `paraphrase_classifier` (MRPC TF-IDF vectorizer) are loaded, `features_for()` invokes `extract_pair_features(pairs, vectorizer=...)` twice because the two vectorizers are distinct objects.
   - This needlessly runs Sentence-BERT (`all-MiniLM-L6-v2`), word n-grams, char n-grams, and exact-match checks **twice** on the exact same candidate pairs.
   - **Fix:** Compute shared features (`sbert_similarity`, `word_ngram_similarity`, `char_ngram_similarity`, `exact_match_indicator`) **once**, and compute only `compute_tfidf_cosine_batch(..., vectorizer=...)` per bundle.

2. **Empty Reference Library (`database/plagisense.sqlite3` has `0` rows):**
   - Module 1 prepared thousands of verified reference passages (`datasets/processed/plagiarism_train.csv` and `plagiarism_val.csv`), yet `database/plagisense.sqlite3` starts empty (`0` rows), preventing out-of-the-box analysis on first launch.
   - **Fix:** Add `seed_module1_reference_documents()` in `database/database.py` (reading actual unique `PAN-PC-11` source documents from `datasets/processed/plagiarism_train.csv`), pre-seed a default subset into `database/plagisense.sqlite3`, and expose a one-click **"Load Module 1 reference documents"** control in the `Reference library` tab of `app.py`.

3. **LSH Candidate Bypass & Missing Retrieval Diagnostics in `src/integration.py`:**
   - When `len(passages) <= 200`, `_candidate_ids()` evaluates every passage exhaustively without reporting LSH statistics; when `len(passages) > 200` and LSH returns `< 40` candidates, `_candidate_ids()` performs an `O(N)` lexical scan for every sentence even when LSH already found candidates.
   - **Fix:** Always query MinHash + LSH first, fall back to bounded lexical scan only when `len(passages) <= 200` (small library exhaustive safety) or when LSH returns `0` candidates (`len(selected) == 0`), and attach `retrieval_stats` (total passages, average LSH candidates, candidate reduction %, processing time) to the `analyze_essay()` payload.

4. **Windows Plain-Text Encoding Fallback in `src/extraction.py`:**
   - `.txt` extraction currently only tries `utf-8-sig`, failing on valid `cp1252` / `latin-1` `.txt` essays commonly exported on Windows.
   - **Fix:** Try `utf-8-sig` first, then `cp1252` / `latin-1` (rejecting null-byte binary files so corrupt files still raise `ValueError`).

5. **Unused `src/similarity.py` Bridge & Missing Model/Highlight Visibility in `app.py`:**
   - `src/similarity.py` was not exercised directly in `src/integration.py`.
   - `app.py` does not show an inline highlighted view of the uploaded essay with suspicious sentences color-coded by category, nor does it display loaded ML model metadata (`models/*_config.json`) or LSH retrieval efficiency metrics.
   - `cached_model_bundles()` in `app.py` lacks a user-friendly `st.error` boundary if a saved Joblib bundle is corrupted.
   - **Fix:** Route pairwise lexical similarity in `src/integration.py` / `src/similarity.py` cleanly without duplication; add native Streamlit inline sentence highlighting (`:red-background[...]`, `:orange-background[...]`, `:blue-background[...]`, `:violet-background[...]`), LSH retrieval metrics, loaded model metadata, Module 1 reference seeding, and full error handling in `app.py`.

---

## 3. Integration & Verification Plan

1. **Harden Extraction & Similarity (`src/extraction.py`, `src/integration.py`, `src/evaluation.py`):**
   - Add safe `cp1252` `.txt` fallback in `src/extraction.py`.
   - Optimize `src/integration.py` to compute SBERT + lexical features once and reuse `compute_tfidf_cosine_batch` per classifier bundle; add `retrieval_stats` and `processing_time_sec`; use `src/similarity.py` cleanly.
   - Update `src/evaluation.py` to carry through `retrieval_stats` / `scoring_method` consistently.
2. **Integrate Module 1 Reference Database (`database/database.py`):**
   - Add `seed_module1_reference_documents()` reading real `PAN-PC-11` documents from `datasets/processed/plagiarism_train.csv` (deduplicated by `source_doc_id` / `content_sha256`).
   - Seed `database/plagisense.sqlite3` with a curated set of real Module 1 reference documents.
3. **Upgrade Streamlit UI (`app.py`):**
   - Add safe `try/except RuntimeError` around `cached_model_bundles()`.
   - Add inline highlighted essay preview (suspicious sentences highlighted by detection category).
   - Add LSH candidate reduction & pipeline timing diagnostics and loaded ML model metadata card.
   - Add "Load Module 1 sample references" action in `Reference library` tab.
   - Validate all accessibility rules (`alt=` on dataframes, real widget labels, Material icons, sentence casing).
4. **End-to-End Testing:**
   - Expand `tests/test_streamlit_integration.py` with `AppTest` UI tests, Module 1 DB seeding tests, LSH + SBERT + ML classifier end-to-end tests, and `cp1252` `.txt` extraction tests.
   - Run full `unittest` suite across all test modules.
   - Start `streamlit run app.py --server.enableAgentApi=true` on localhost, exercise interactive endpoints via `/_stcore/agent/interact`, check console logs for zero warnings/errors, and stop the server cleanly.
