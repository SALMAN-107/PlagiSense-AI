# PlagiSense AI — Module 1 Dataset Documentation

**Module:** Dataset Collection, Exploration, Cleaning, Preparation, and Leak-Free Splitting  
**Code & Notebooks:**
- Reusable Pipeline: [`src/dataset_pipeline.py`](../src/dataset_pipeline.py)
- Exploration Notebook: [`notebooks/dataset_exploration.ipynb`](../notebooks/dataset_exploration.ipynb)
- Cleaning & Splitting Notebook: [`notebooks/dataset_cleaning.ipynb`](../notebooks/dataset_cleaning.ipynb)
- Summary Table: [`reports/dataset_summary.csv`](dataset_summary.csv)
- Test Suite: [`tests/test_dataset_pipeline.py`](../tests/test_dataset_pipeline.py)

---

## 1. Objective & Task Separation Policy

PlagiSense AI distinguishes two fundamentally different NLP problems:

1. **Plagiarism Detection (`task_type = "plagiarism_detection"`)**: Identifying whether a suspicious passage (`text_b`) derives from an external source passage (`text_a`) across varying obfuscation strategies (verbatim copy, low/high artificial obfuscation, simulated human rewriting), contrasted against verified non-plagiarized pairs.
2. **Paraphrase Identification (`task_type = "paraphrase_identification"`)**: Determining whether two texts (`text_a`, `text_b`) express equivalent semantic meaning.

> **Core Label Rule:** Paraphrases (from **MRPC** and **Webis-CPC-11**) are **never** labeled as plagiarism. While paraphrased passages can be used downstream by semantic similarity modules (`src/semantic_detection.py`), plagiarism classification (`src/classifier.py`) trains and evaluates strictly on plagiarism-annotated data (`PAN-PC-11`), with paraphrase datasets kept in dedicated `paraphrase_*` splits.

---

## 2. Official Download Resources & Extraction Guide

| Corpus | Official Resource / Persistent DOI | Distribution Format | Extraction Instructions |
|---|---|---|---|
| **PAN Plagiarism Corpus 2011 (PAN-PC-11)** | [Zenodo 3250095](https://zenodo.org/record/3250095) (DOI: `10.5281/zenodo.3250095`) | Multi-part RAR (`pan-plagiarism-corpus-2011.part1.rar`, `part2.rar`) | `unrar x pan-plagiarism-corpus-2011.part1.rar datasets/raw/` (or `7z x`) |
| **Webis Crowd Paraphrase Corpus 2011 (Webis-CPC-11)** | [Zenodo 3251771](https://zenodo.org/record/3251771) (DOI: `10.5281/zenodo.3251771`) | ZIP archive (`Webis-CPC-11.zip`) | Windows: `Expand-Archive Webis-CPC-11.zip datasets/raw/` \| Linux/macOS: `unzip` |
| **Microsoft Research Paraphrase Corpus (MRPC)** | [MSRParaphraseCorpus.msi](https://download.microsoft.com/download/D/4/6/D46FF87A-F6B9-4252-AA8B-3604ED519838/MSRParaphraseCorpus.msi) | Windows Installer (`.msi`) | Windows: `msiexec /a MSRParaphraseCorpus.msi /qn TARGETDIR=<abs_dir>` \| Linux/macOS: `cabextract` |

---

## 3. Actual Raw Corpus Inspection & Annotation Differences

Inspection of `datasets/raw/` revealed critical structural and semantic differences across the three corpora:

### 3.1 PAN-PC-11 (`datasets/raw/pan-plagiarism-corpus-2011/`)
- **Folder Layout:**
  - `external-detection-corpus/suspicious-document/`: All 23 `part*` subdirectories populated (**11,093** `.txt` + **11,093** `.xml`; 0 empty `.txt`).
  - `external-detection-corpus/source-document/`: **Partially extracted on disk** — only `part1` (500 `.txt` + 500 `.xml`), `part10` (192 `.txt` + 194 `.xml` with some unpaired files), and `part15` (500 `.txt` + 500 `.xml`) are populated, totaling **1,192** `.txt` and **1,194** `.xml` files across 23 `part*` directories.
  - `intrinsic-detection-corpus/suspicious-document/`: Contains 10 `part*` subdirectories with **0 files** (empty).
- **Document & Annotation Format:**
  - UTF-8 plain text (`.txt`, LF line endings) paired with `.xml` standoff annotations (`<document reference="...">`).
  - `<feature name="about" ...>` provides `authors`, `title`, `lang`.
  - `<feature name="plagiarism" ...>` provides character-level offsets (`this_offset`, `this_length`, `source_reference`, `source_offset`, `source_length`), `type` (`artificial`, `simulated`, `translation`), `obfuscation` (`none`, `low`, `high`, omitted on `simulated`/`translation`), `this_language`, and `source_language`.
- **Coverage Audit:**
  - Out of **49,621** annotated plagiarism passages across **5,547** plagiarized suspicious documents, **5,336** passages have their referenced `source-document` `.txt` present on disk (**4,779** monolingual English `en -> en` [`4,301 artificial`, `478 simulated`], plus **557** cross-lingual `translation` [`284 es -> en`, `273 de -> en`]).
  - PAN-PC-11 only annotates *positive* plagiarism spans; **5,546** suspicious documents have zero plagiarism features (`clean_suspicious_docs`).

### 3.2 Webis-CPC-11 (`datasets/raw/Webis-CPC-11/`)
- **Folder Layout:** Flat directory of **23,577** files forming **7,859** complete triplets (`<id>-original.txt`, `<id>-paraphrase.txt`, `<id>-metadata.txt`).
- **Annotation Format:** `Key: Value` metadata (`HITId`, `WorkerId`, `WorkTimeInSeconds`, `Paraphrase: Yes|No`).
- **Label Semantics:** `Paraphrase: Yes` (`4,067`) denotes accepted crowdsourced paraphrases; `Paraphrase: No` (`3,792`) denotes **rejected Mechanical Turk attempts** — which include both empty/spam entries (`""`, `"yes"`, `"(quietly) RITA"`) and near-verbatim copies where workers failed to paraphrase.
- **Quality & Grouping Hazards:** **344** pairs have `< 20` characters after normalization; **188** exact duplicate `(text_a_norm, text_b_norm)` pairs exist; **3,860** repeated normalized original passages appear across multiple HITs/workers.

### 3.3 MRPC (`datasets/raw/mrpc/`)
- **Files:** `msr_paraphrase_train.txt` (`4,076` pairs), `msr_paraphrase_test.txt` (`1,725` pairs), `msr_paraphrase_data.txt` (`10,948` sentence provenance records with `Sentence ID`, `Author`, `URL`, `Agency`, `Date`, `Web Date`).
- **Annotation Format:** Tab-separated (`Quality`, `#1 ID`, `#2 ID`, `#1 String`, `#2 String`). Binary `1` = semantically equivalent newswire paraphrase (`3,900` raw), `0` = non-paraphrase (`1,901` raw).
- **Leakage Hazard Found:** **264** sentence IDs overlap between the official Microsoft `train` and `test` files, requiring connected-component re-splitting.

### 3.4 Side-by-Side Comparison

| Property | PAN-PC-11 | Webis-CPC-11 | MRPC |
|---|---|---|---|
| **Task** | Plagiarism Detection | Paraphrase Identification | Paraphrase Identification |
| **Granularity** | Multi-sentence book/essay passages (median ~361 words) | Crowd paragraphs (median ~244–275 words) | Single newswire sentences (median 19 words) |
| **Text Storage** | Separate `.txt` documents | 2 `.txt` files per pair | Inline TSV columns |
| **Annotation Format** | XML character offsets (`this_offset`, `source_offset`) | `*-metadata.txt` (`Paraphrase: Yes/No`) | Binary TSV column `Quality` (`1`/`0`) |
| **Negative Class Meaning** | Verified non-plagiarized document/span pairs | Rejected MTurk paraphrase attempts | Related non-paraphrase news sentences |
| **Key Identifiers** | `source_doc_id`, `candidate_doc_id`, char offsets | `HITId`, `WorkerId`, pair ID | `#1 ID`, `#2 ID`, `URL`, `Agency` |

---

## 4. Cleaning, Normalization & Preparation Pipeline

Implemented in [`src/dataset_pipeline.py`](../src/dataset_pipeline.py) and executed in [`notebooks/dataset_cleaning.ipynb`](../notebooks/dataset_cleaning.ipynb):

1. **PAN-PC-11 Pair Construction:**
   - Extracted all **4,779** monolingual English plagiarism passages (`artificial_none`: 135, `artificial_low`: 2,129, `artificial_high`: 2,037, `simulated`: 478) using exact UTF-8 LF character slicing (`encoding='utf-8-sig', newline=''`).
   - Preserved the **557** cross-lingual translation passages separately in `datasets/processed/pan_crosslingual_plagiarism.csv` (`556` after deduplicating 1 normalized pair).
   - Constructed **4,779** length-matched verified non-plagiarism pairs (`2,389` from clean suspicious docs + `2,390` from non-overlapping intervals outside annotated plagiarism spans), sampled strictly within disjoint document pools so negative sampling never bridges train/val/test components.
2. **Missing Values & Invalid Records:**
   - Dropped rows with null `text_a`, `text_b`, or `label` (`0` rows across the three corpora).
   - Removed invalid/spam records with normalized `< 20` characters or `< 3` words: removed **345** spam/empty entries from Webis-CPC-11 (0 removed from PAN EN or MRPC, whose shortest sentence is 35 chars / 5 words).
3. **Deduplication & Conflict Removal:**
   - Removed exact normalized `(text_a_norm, text_b_norm)` duplicates: **165** from Webis-CPC-11 (plus **2** conflicting-label pairs), **2** from MRPC, **1** from PAN cross-lingual, **0** from PAN EN.
4. **Text Preservation & Normalization:**
   - Original text is preserved verbatim in `text_a` and `text_b`.
   - `text_a_norm` and `text_b_norm` apply Unicode NFKC normalization, smart quote/dash standardization, control-character removal, and whitespace collapsing (retaining casing so downstream modules in `src/preprocessing.py` can choose case-sensitive vs lowercased tokenization).

---

## 5. Leak-Free Connected-Component Grouping & Split Summary

To guarantee **zero data leakage**, an undirected graph links pairs sharing any `source_doc_id`, `candidate_doc_id`, `text_a_norm` hash, or `text_b_norm` hash. Connected components are assigned deterministically via `split_by_group_stratified()` (`70% train / 15% val / 15% test`), preserving both group boundaries and class ratios.

| Dataset / Cohort | Task | Raw Pairs | Removed | Clean Total | Train (Pos Rate) | Val (Pos Rate) | Test (Pos Rate) | Cross-Split Overlap |
|---|---|---:|---:|---:|---|---|---|---:|
| **PAN-PC-11 (EN)** | `plagiarism_detection` | 9,558 | 0 | **9,558** | 6,692 (0.500) | 1,433 (0.502) | 1,433 (0.498) | **0** |
| **Webis-CPC-11** | `paraphrase_identification` | 7,859 | 512 | **7,347** | 5,144 (0.551) | 1,101 (0.560) | 1,102 (0.559) | **0** |
| **MRPC** | `paraphrase_identification` | 5,801 | 2 | **5,799** | 4,059 (0.672) | 870 (0.672) | 870 (0.672) | **0** |
| **Combined Paraphrase** | `paraphrase_identification` | — | — | **13,146** | 9,203 (0.604) | 1,971 (0.610) | 1,972 (0.609) | **0** |

*(Auxiliary cross-lingual set: `datasets/processed/pan_crosslingual_plagiarism.csv` contains 556 cleaned `es/de -> en` passages.)*

---

## 6. Output Files & Downstream Module Compatibility

### Generated Files
- **`datasets/processed/`**:
  - `plagiarism_train.csv`, `plagiarism_val.csv`
  - `paraphrase_train.csv`, `paraphrase_val.csv`
  - `webis_cpc11_train.csv`, `webis_cpc11_val.csv`
  - `mrpc_train.csv`, `mrpc_val.csv`
  - `pan_crosslingual_plagiarism.csv`
- **`datasets/test/`**:
  - `plagiarism_test.csv`
  - `paraphrase_test.csv`
  - `webis_cpc11_test.csv`
  - `mrpc_test.csv`
- **`reports/`**:
  - `dataset_summary.csv`
  - `dataset_documentation.md`
  - `figures/eda_label_distributions.png`, `eda_text_length_distributions.png`, `eda_leakage_and_anomalies.png`, `cleaning_before_after.png`, `split_balance_and_leakage.png`

### Standardized Schema (`STANDARD_PAIR_COLUMNS`)
Every processed and test CSV shares an identical 27-column schema compatible with downstream PlagiSense AI modules:
- **Core Inputs:** `pair_id`, `text_a`, `text_b` (verbatim original), `text_a_norm`, `text_b_norm` (normalized)
- **Labels & Task:** `task_type`, `dataset_source`, `label` (`1`/`0`), `label_name`, `fine_label`, `obfuscation`
- **Provenance & Offsets:** `source_doc_id`, `candidate_doc_id`, `source_offset`, `source_length`, `suspicious_offset`, `suspicious_length`, `source_language`, `candidate_language`, `metadata_json`
- **Length Diagnostics & Split:** `len_a_chars`, `len_b_chars`, `len_a_words`, `len_b_words`, `length_ratio`, `group_id`, `split`

**Module Mapping:**
- `src/preprocessing.py`: Reads `text_a_norm` / `text_b_norm` (or raw `text_a` / `text_b`) for tokenization, stopword removal, and lemmatization.
- `src/exact_matching.py`, `src/minhash_lsh.py`, `src/similarity.py`: Consume `(text_a_norm, text_b_norm)` and `source_doc_id` / `candidate_doc_id` from `plagiarism_*.csv`.
- `src/semantic_detection.py`: Consumes `(text_a, text_b)` from both `paraphrase_*.csv` (semantic equivalence / paraphrase calibration) and `plagiarism_*.csv` (obfuscated plagiarism).
- `src/classifier.py` & `src/evaluation.py`: Train on `plagiarism_train.csv`, tune thresholds on `plagiarism_val.csv`, and report held-out metrics on `datasets/test/plagiarism_test.csv` (and paraphrase robustness on `mrpc_test.csv` / `webis_cpc11_test.csv`).

---

## 7. Verification & Testing Instructions

Run all unit and data-integrity checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest -v tests/test_dataset_pipeline.py
```

Re-execute both notebooks end-to-end:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/dataset_exploration.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/dataset_cleaning.ipynb
```
