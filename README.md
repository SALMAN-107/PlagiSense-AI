# PlagiSense AI

PlagiSense AI is a Streamlit-based academic text-similarity screening system. It accepts PDF, DOCX, and TXT essays, compares their sentences with a local reference library, identifies exact and near-duplicate matches, surfaces potential paraphrases, and optionally uses trained machine-learning classifiers. It also provides HTML/PDF reports, analysis history, and an optional Internet Search workflow for discovering public web and academic sources.

> **Important:** PlagiSense AI is a decision-support and screening tool. Similarity scores and model predictions are not proof of plagiarism. A human reviewer must inspect source context, citations, quotation, common phrases, and institutional rules before drawing conclusions.

## 1. Problem statement

Manual similarity review is time-consuming, and simple string matching misses rewritten passages. Conversely, semantic similarity alone can flag unrelated text that discusses the same topic. PlagiSense combines exact matching, lexical similarity, approximate candidate retrieval, sentence embeddings, and task-specific classifiers to help reviewers find passages that deserve closer inspection.

The project keeps two supervised-learning tasks separate:

- **Plagiarism detection:** trained on PAN-PC-11 plagiarism annotations.
- **Paraphrase identification:** trained on MRPC and Webis-CPC-11 paraphrase annotations.

A paraphrase label is not treated as a plagiarism label. The final result is an evidence-oriented screening summary, not an academic misconduct verdict.

## 2. Main features

- PDF (text layer), DOCX, and TXT extraction; 20 MB upload limit.
- Local reference library stored in SQLite, with optional sample references seeded from the prepared PAN training data.
- Unicode normalization and paragraph-aware sentence segmentation.
- Exact sentence and contiguous-span matching.
- Word n-gram, TF-IDF, character n-gram, and Sentence-BERT similarity features.
- MinHash/LSH candidate retrieval combined with lexical ranking and bounded candidate analysis.
- Optional plagiarism and paraphrase classifier bundles, with model confidence distinguished from task-specific positive-class probabilities.
- Sentence-level categories: exact match, near-duplicate match, potential paraphrase, model-flagged similarity, and no significant match.
- Interactive result filters, sentence highlights, source comparisons, and retrieval diagnostics.
- Downloadable self-contained HTML and PDF reports.
- SQLite analysis history, consent-based submitted-text retention, individual deletion, and confirmed clear-all history.
- Optional Internet Search for academic metadata and public web source discovery, followed by bounded public-page text comparison. Search providers and external access are not guaranteed to return complete coverage.

## 3. System architecture

```mermaid
flowchart TD
    A[Streamlit UI] --> B[Upload validation]
    B --> C[PDF / DOCX / TXT extraction]
    C --> D[Unicode normalization and sentence splitting]
    D --> E[Local SQLite reference library]
    E --> F[Candidate retrieval: MinHash/LSH + lexical indexes]
    F --> G[Exact, n-gram and TF-IDF comparison]
    G --> H[Sentence-BERT semantic features]
    H --> I[Task-specific classifier bundles]
    I --> J[Evaluation summary and sentence categories]
    J --> K[Interactive results]
    J --> L[HTML / PDF reports]
    J --> M[SQLite analysis history]
    N[Optional Internet Search] --> O[Academic / web discovery]
    O --> P[Bounded public source retrieval and comparison]
    P --> K
```

### Core source map

| Component | Main files | Responsibility |
|---|---|---|
| Streamlit application | `app.py` | UI, upload workflow, results, Internet Search, reports, history |
| Extraction | `src/extraction.py` | PDF/DOCX/TXT validation and extraction |
| Preprocessing | `src/preprocessing.py` | Unicode normalization and sentence segmentation |
| Exact matching | `src/exact_matching.py` | Exact sentences and contiguous spans |
| Lexical similarity | `src/similarity.py` | Word n-gram and TF-IDF similarity |
| Candidate retrieval | `src/minhash_lsh.py`, `src/integration.py` | MinHash/LSH, lexical candidate expansion, orchestration |
| Semantic features | `src/semantic_detection.py` | Sentence-BERT embeddings and pair features |
| Classifiers | `src/classifier.py` | Training, validation-based selection, evaluation, Joblib bundles |
| Evaluation | `src/evaluation.py` | Sentence counts and suspicious-text coverage |
| Persistence | `database/database.py` | SQLite reference documents, analysis metadata/results, history deletion |
| Reports | `reports/report_generator.py` | HTML and PDF report generation |
| Dataset preparation | `src/dataset_pipeline.py` | Dataset loading, cleaning, grouping, leak-free splits |
| Optional online discovery | `src/online_search.py`, `src/academic_search.py`, `src/web_search.py`, `src/source_fetcher.py`, `src/web_comparison.py` | Academic/web discovery and public-page comparison |

## 4. Technology stack

- Python 3.10–3.13 (CI uses Python 3.11)
- Streamlit 1.57
- pandas, NumPy, scikit-learn, Joblib
- Sentence-Transformers / PyTorch / Transformers
- datasketch (MinHash and LSH)
- PyPDF2 and python-docx
- SQLite
- ReportLab
- Jupyter notebooks for dataset exploration, preparation, and model experiments
- Git and Git LFS for prepared CSV datasets

Exact direct dependency pins are in [requirements.txt](requirements.txt).

## 5. Installation

### Windows PowerShell

```powershell
git clone https://github.com/SALMAN-107/PlagiSense-AI.git
cd PlagiSense-AI

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the Python executable directly:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/SALMAN-107/PlagiSense-AI.git
cd PlagiSense-AI

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first Sentence-BERT use may download `all-MiniLM-L6-v2` if the model is not cached. This initial download and model initialization can take substantially longer than subsequent analyses.

## 6. Dataset setup and Git LFS

Prepared CSV datasets are tracked using Git LFS. Install Git LFS before pulling the data:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

Check that a prepared CSV contains actual CSV data, not a pointer beginning with:
```text
version https://git-lfs.github.com/spec/v1
```

GitHub's **Download ZIP** may not provide the actual LFS objects. Use an LFS-enabled clone. Detailed instructions and corpus provenance are in [datasets/README.md](datasets/README.md) and [reports/dataset_documentation.md](reports/dataset_documentation.md).

The raw PAN-PC-11, Webis-CPC-11, and MRPC corpora are not included as a replacement for their original licensed distributions. Obtain each corpus from its official distribution source and follow its terms. Place the extracted raw data in the directory layout expected by `src/dataset_pipeline.py`.

### Dataset task separation and splits

- PAN-PC-11 is used for plagiarism detection.
- MRPC and Webis-CPC-11 are used for paraphrase identification.
- The pipeline groups related pairs by source/document identifiers and normalized text before assigning train/validation/test splits to reduce cross-split leakage.
- The recorded dataset summary contains 9,558 PAN pairs, 7,347 cleaned Webis-CPC-11 pairs, and 5,799 cleaned MRPC pairs. The combined paraphrase cohort contains 13,146 pairs. See [reports/dataset_summary.csv](reports/dataset_summary.csv) for split-level counts.

## 7. Run the application

From the repository root with the virtual environment active:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

Suggested first-use workflow:

1. Open **Reference library** and upload one or more source documents, or use the in-app Module 1 sample-reference loader if the prepared plagiarism training CSV has been restored with Git LFS.
2. Open **Analyze essay** and upload a PDF, DOCX, or TXT file.
3. Review the extracted-text preview.
4. Leave the essay-content retention option unchecked unless you explicitly consent to storing the submitted essay and sentence-level text.
5. Run the analysis and inspect the highlighted sentences, categories, source comparisons, and similarity features.
6. Download the HTML or PDF report.
7. Use **Analysis history** to inspect previous metadata and delete individual entries or clear history after confirmation.

The application creates/initializes the default SQLite database at `database/plagisense.sqlite3`. This local database is ignored by Git. Back it up securely if you need to preserve reference documents and history.

## 8. Optional Internet Search configuration

The Internet Search feature is retained. It is separate from the local reference-library workflow.

- Academic discovery uses OpenAlex and Semantic Scholar; Crossref can be included as an optional provider.
- General web discovery uses Brave Search and requires `BRAVE_SEARCH_API_KEY`.
- `OPENALEX_EMAIL` and `SEMANTIC_SCHOLAR_API_KEY` are optional provider settings.

Set secrets in your shell or local environment; do not commit API keys. For the current PowerShell session:
```powershell
$env:BRAVE_SEARCH_API_KEY = "your-key"
$env:OPENALEX_EMAIL = "you@example.com"
$env:SEMANTIC_SCHOLAR_API_KEY = "your-key"
```

For Linux/macOS:
```bash
export BRAVE_SEARCH_API_KEY="your-key"
export OPENALEX_EMAIL="you@example.com"
export SEMANTIC_SCHOLAR_API_KEY="your-key"
```

Search results may be metadata/snippet-only. Public-page fetching is bounded and permission-aware; inaccessible, paywalled, login-only, unsupported, or disallowed pages may not be compared. Never interpret search coverage as exhaustive.

## 9. Model training procedure

Training is performed through the project's Jupyter workflows and reusable functions; it is not an automatic step when the Streamlit app starts.

1. Restore the prepared datasets with Git LFS, or obtain and extract the original corpora into `datasets/raw/`.
2. Run `notebooks/dataset_exploration.ipynb` to inspect corpus structure, labels, and distributions.
3. Run `notebooks/dataset_cleaning.ipynb` to clean, normalize, deduplicate, group related pairs, and produce the prepared splits under `datasets/processed/` and `datasets/test/`.
4. Use `notebooks/04_minhash_lsh.ipynb` for retrieval experiments and `notebooks/05_semantic_classification.ipynb` for semantic features and classifier experiments.
5. The reusable training API is `src.classifier.train_and_evaluate_models(...)`. It compares Logistic Regression, Random Forest, and calibrated SVM pipelines. The model-selection criterion is validation F1; the test split is for final evaluation, not model selection.
6. Save the selected pipeline, TF-IDF preprocessing object, label encoder, and configuration using `src.classifier.save_model_bundle(...)`. The app loads the `*_classifier_bundle.joblib` files from `models/`.

Keep the plagiarism and paraphrase training tasks separate. Do not retrain on test rows or use test results to select hyperparameters. See the notebooks and [dataset documentation](reports/dataset_documentation.md) for data-specific processing details.

## 10. Evaluation methodology

The classifier evaluation reports accuracy, precision, recall, F1, ROC-AUC, confusion-matrix counts, training time, and test inference time. Model selection is based on validation F1. The dataset pipeline uses group-aware splits to avoid related source/text pairs crossing train, validation, and test partitions.

The end-to-end screening pipeline is also checked with controlled examples covering copied text, lightly modified copied text, paraphrased text, unrelated text, and technical original text. Retrieval is approximate: MinHash/LSH is combined with lexical candidate ranking, but no retrieval method guarantees discovery of every source or paraphrase.

**Interpretation of the UI coverage indicator:** it is the number of words in unique sentences flagged for review divided by all essay words. It is not an average model score and must not be called a “plagiarism percentage”.

## 11. Recorded performance results

The following are recorded project evaluation results, not a promise of performance on every essay or reference corpus.

### Saved classifier-bundle evaluation (QA record)

| Task / evaluation set | Rows | Accuracy | Precision | Recall | F1 | Confusion matrix (TN, FP, FN, TP) |
|---|---:|---:|---:|---:|---:|---|
| Plagiarism / PAN test | 1,434 | 0.9686 | 0.9786 | 0.9582 | 0.9683 | (702, 15, 30, 687) |
| Paraphrase / MRPC test | 870 | 0.7517 | 0.8111 | 0.8222 | 0.8166 | (173, 112, 104, 481) |

These values are transcribed from [reports/QA_REPORT.md](reports/QA_REPORT.md), which records that the values reproduce the saved bundle configurations. The MRPC result is not a metric for the combined Webis + MRPC paraphrase cohort.

### Model comparison experiment

[reports/module4_model_comparison.csv](reports/module4_model_comparison.csv) contains a separate comparison of three candidate classifiers. For transparency, its test F1 values were:

| Task | Logistic Regression | Random Forest | SVM |
|---|---:|---:|---:|
| Paraphrase identification | 0.7863 | 0.7802 | 0.8166 |
| Plagiarism detection | 0.9666 | 0.9694 | 0.9696 |

The comparison file is an experiment-level artifact and does not exactly match the saved-bundle QA table above. Treat them as separate recorded evaluation snapshots, not interchangeable measurements. Full precision/recall/ROC-AUC and timing values are in the CSV.

### Recorded end-to-end timing

The QA report records a cold model-start scenario of 122.8027 seconds, warm analysis scenarios of approximately 0.9–1.15 seconds, cold peak traced memory of 260.09 MiB, and warm peak traced memory of approximately 0.10–0.12 MiB. These timings were recorded with three reference documents and are environment-specific.

### Existing figures

These are committed experiment/analysis figures, not screenshots of the live Streamlit UI:

![Classifier precision, recall, and F1 comparison](reports/figures/module4_precision_recall_f1.png)

![MinHash LSH candidate reduction](reports/figures/minhash_lsh_candidate_reduction.png)

No live application screenshots are currently committed. To capture UI screenshots, run the app locally with representative sample references and test documents; avoid including private essay text or API keys.

## 12. Original vs improved system: evidence-based comparison

The repository's improvement history includes sentence-boundary and paragraph handling, report generation/highlighting, accurate uncapped history totals, LFS pointer diagnostics, stronger classifier input validation, more robust hybrid candidate retrieval, and safe analysis-history deletion.

| Area | Earlier behavior / gap recorded in project history | Current documented behavior |
|---|---|---|
| Sentence preprocessing | Paragraph boundaries and sentence splits could be lost or mishandled | Paragraph-aware splitting with common abbreviation/decimal handling and regression tests |
| Retrieval | LSH-only candidate results could omit useful matches in some cases | LSH is combined with lexical ranking/expansion and bounded candidate analysis |
| Evaluation summary | Duplicate result rows could inflate document-level flagged coverage | Unique submitted sentences are counted and coverage is capped at 100% |
| Reports | PDF generation/highlighting had gaps | HTML and PDF reports are generated; suspicious sentences are highlighted and text is escaped |
| History count | Sidebar count could reflect only the latest 50 displayed rows | Separate uncapped total count |
| History deletion | No safe individual/bulk analysis-history deletion | Confirmed deletion of one analysis or all analyses, transactional DB operations, associated result cleanup, references preserved |
| Dataset setup | Missing/unresolved LFS data could fail later during CSV loading | Explicit pointer detection and recovery instructions |
| Classifier inputs | Invalid split sizes, labels, or non-finite features could produce misleading training/evaluation | Input invariants are validated before fitting |

**No controlled numerical before/after benchmark of the entire original application is present in the repository.** Therefore this README does not claim that overall model accuracy, detection recall, or end-to-end latency improved by a particular percentage. The numerical results above are the available current evaluation records.

## 13. Limitations

- Scanned PDFs without an embedded text layer are not OCR-processed.
- Cold Sentence-BERT initialization/download can be slow and depends on network/cache/device.
- LSH candidate retrieval is approximate and cannot guarantee complete source discovery.
- Similarity and classifier predictions can produce false positives and false negatives.
- The saved paraphrase bundle is evaluated on MRPC in the cited QA record; it should not be presented as a validated result on the combined Webis + MRPC test cohort.
- Online search depends on provider availability, credentials, rate limits, robots rules, page accessibility, and the bounded fetcher. Search coverage is not exhaustive.
- No external authentication, hosted multi-user deployment, or institutional access-control layer is included.
- Local SQLite contains reference-document text; protect it and any consent-retained essay content with appropriate OS/account permissions.
- The project is not a certified plagiarism adjudication or legal tool.

## 14. Troubleshooting

| Problem | Recommended action |
|---|---|
| `git lfs pull` unavailable | Install Git LFS, run `git lfs install`, then `git lfs pull`. |
| Dataset CSV starts with an LFS pointer header | The real object is not present. Pull LFS objects; do not parse the pointer as CSV. |
| Module 1 reference loader reports missing dataset | Restore `datasets/processed/plagiarism_train.csv` with Git LFS or regenerate it from the licensed raw corpus. |
| First analysis is slow | Sentence-BERT may be downloading/initializing. Allow the first run to complete; later runs can use cached weights. |
| Model bundle missing/corrupt | Check that the expected `*_classifier_bundle.joblib` file is present in `models/`; retrain using the notebook workflow if necessary. |
| No matches or no useful source candidates | Confirm that the reference library contains readable text and that the essay has extractable text. Retrieval is approximate. |
| PDF extracts no text | It may be scanned/image-only. OCR is not currently implemented; use a text-layer PDF or TXT/DOCX. |
| Brave web search reports missing credentials | Set `BRAVE_SEARCH_API_KEY` in the environment before launching Streamlit. |
| SQLite error or locked database | Close other processes using the same local database, check write permissions, and preserve a backup before manual database repair. |
| Streamlit port is occupied | Run `streamlit run app.py --server.port 8502` and open the URL it prints. |

## 15. Tests and verification

Run the complete local unittest discovery suite:

```bash
python -m unittest discover -s tests -v
```

Compile application modules:

```bash
python -m compileall -q app.py src database reports
```

The GitHub Actions workflow `.github/workflows/core-regressions.yml` runs focused regression suites for preprocessing, reports, database history, history deletion, LFS diagnostics, hybrid retrieval, dataset preparation, MinHash/LSH, semantic/classifier behavior, and evaluation summaries.

See [reports/QA_REPORT.md](reports/QA_REPORT.md) for the recorded functional test summary and [docs/FINAL_VERIFICATION.md](docs/FINAL_VERIFICATION.md) for the final verification scope and known gaps.
