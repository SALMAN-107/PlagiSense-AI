# PlagiSense AI

PlagiSense AI is a Streamlit essay-similarity screening application. It extracts PDF,
DOCX, or TXT documents; retrieves candidate reference passages with MinHash/LSH; and
compares sentences with exact matching, n-gram, TF-IDF, Sentence-BERT, and available
trained classifier models.

Similarity results are indicators for human review, not definitive proof of plagiarism.

## Requirements

- Python 3.10–3.13 (the pinned dependency set is intended for this range)
- The packages listed in `requirements.txt`
- Network access on first use if the Sentence-BERT model
  (`all-MiniLM-L6-v2`) is not already cached

## Repository file map

- `app.py`: Streamlit entry point, upload workflow, dashboard, history, and report download.
- `src/extraction.py`: PDF, DOCX, and TXT validation and extraction.
- `src/preprocessing.py`: Unicode normalization and sentence segmentation.
- `src/minhash_lsh.py`: word shingling, MinHash signatures, LSH indexing, and retrieval.
- `src/exact_matching.py`: exact sentence and contiguous-span matching.
- `src/similarity.py`: traditional word n-gram and TF-IDF similarity helpers.
- `src/semantic_detection.py`: Sentence-BERT embeddings and 5-feature pair extraction.
- `src/classifier.py`: classifier training, evaluation, bundle persistence, and prediction.
- `src/integration.py`: normalized end-to-end orchestration of all detection stages.
- `src/dataset_pipeline.py`: Module 1 dataset collection, cleaning, grouping, and splitting.
- `database/database.py`: SQLite reference-library (including Module 1 seeding) and analysis-history persistence.
- `database/plagisense.sqlite3`: default local SQLite database.
- `reports/report_generator.py`: escaped, self-contained HTML and ReportLab PDF report generation.
- `models/*_classifier_bundle.joblib`: trained plagiarism and/or paraphrase classifier bundles.
- `datasets/processed/` and `datasets/test/`: prepared training, validation, and test data.
- `tests/`: unit and integration test suites.

Trained classifier bundles in `models/` are optional at runtime. If they are absent,
the application still runs the lexical and Sentence-BERT comparisons. Model artifacts
are excluded from source control; place the project's `*_classifier_bundle.joblib`
files in `models/` to enable classification.

## Setup

From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Prepared CSV datasets use Git LFS. After cloning, restore them with:

```powershell
git lfs install
git lfs pull
```

Do not use GitHub's Download ZIP as a substitute for an LFS-enabled clone; it may
contain pointer files instead of the actual large CSV data. See [datasets/README.md](datasets/README.md).

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Using the application

1. Open **Reference library** and add one or more PDF, DOCX, or TXT source documents.
   Reference text is stored in the local SQLite database for later comparisons.
2. Open **Analyze essay**, upload an essay, and review the extracted text preview.
3. Keep the essay-retention consent unchecked unless you explicitly want its text and
   sentence-level results saved permanently.
4. Select **Analyze essay**. The app displays progress, suspicious passages, source
   comparisons, similarity measurements, and optional classifier predictions.
5. Download the self-contained HTML or PDF report or open **Analysis history** to
   review prior metadata and aggregate results.

The upload limit is 20 MB per file. Scanned PDFs without an embedded text layer are
not OCR-processed and will be reported as having no extractable text.

## Similarity interpretation

- **Exact match:** normalized whole-sentence equality or a shared contiguous span of at
  least eight words.
- **Near-duplicate match:** word bigram Jaccard similarity of at least `0.55`, or TF-IDF
  cosine similarity of at least `0.72`.
- **Potential paraphrase:** Sentence-BERT cosine similarity of at least `0.65` with
  word bigram similarity below `0.55`, or a positive paraphrase-model result with
  semantic similarity of at least `0.55` and word bigram similarity below `0.55`.
- **Model-flagged similarity:** a positive prediction from the trained plagiarism model
  that did not meet the preceding explicit rules.

The document-level **suspicious-text coverage indicator** is:

```text
words in sentences flagged as exact, near-duplicate, potential paraphrase,
or model-flagged similarity / all essay words * 100
```

It is a transparent measure of how much submitted text was flagged for review. It is
not an average of similarity scores and must not be interpreted as a plagiarism
percentage.

Candidate reference passages are sentences indexed with MinHash/LSH. For libraries of
up to 200 passages, the analyzer ranks the full library lexically before capping feature
analysis at 40 candidates per submitted sentence. Larger libraries combine LSH results with a bounded lexical shortlist before feature
analysis, then deduplicate candidates and cap the shortlist at 40. This reduces the risk
that partial LSH hits hide a relevant candidate. Retrieval remains approximate: no
candidate strategy can guarantee finding every paraphrase.

## Data handling

- The default SQLite file is `database/plagisense.sqlite3`.
- Analysis history stores filenames, dates, result measurements, and aggregate counts.
- Uploaded essay text and sentence-level submitted text are **not** persisted unless
  the user opts in for that analysis. The consent option is unchecked by default.
- Matching passage excerpts are also retained only when that consent is given; source
  IDs/names and similarity measurements remain available in history.
- Reference document text is stored because it is needed for subsequent analysis.
- This application is intended for local use. Protect the database and reference
  documents according to your institution's data-handling requirements.

## Validation and demonstration

Run the project tests with:

```powershell
python -m unittest discover -s tests -v
```

To demonstrate the UI without screenshots, start the app and add sample reference
files in the Reference library. Then upload an essay containing (a) one copied
reference sentence, (b) one rewritten sentence from a source, and (c) one unrelated
original sentence. Run analysis and inspect the three source-comparison outcomes,
then download the HTML report. The live Streamlit interface provides the application
screenshots/demonstration in the browser.
