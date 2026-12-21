# PlagiSense AI - Testing and Quality Assurance Report

## Test summary

- Final executed suite: **23 tests passed, 0 failed**
- Streamlit startup: HTTP 200 confirmed at `http://127.0.0.1:8501`
- Python source compilation: passed
- PDF report regression: passed
- HTML report escaping and highlighting: passed
- Leakage and label audit: passed

## Functional coverage executed

The automated suite executed:

- TXT, DOCX, and text-layer PDF extraction
- Empty, unsupported, oversized, invalid, and unextractable upload handling
- Text preprocessing and sentence splitting
- Exact matching and contiguous-span matching
- Word n-gram and character n-gram similarity
- TF-IDF cosine similarity
- Word-shingle MinHash and LSH retrieval
- Sentence-BERT embedding and semantic similarity
- Saved paraphrase and plagiarism classifier bundles
- SQLite analysis persistence and retention consent behavior
- HTML report escaping and highlighting
- PDF report generation
- Missing and present reference-document analysis behavior

The five real end-to-end scenarios produced:

| Scenario | Category observed |
|---|---|
| Completely copied text | exact match |
| Slightly modified copied text | potential paraphrase |
| Paraphrased text | potential paraphrase |
| Unrelated text | no significant match |
| Technical original text | no significant match |

These scenario checks used both saved classifier bundles and the real pipeline.

## Performance measurements

The scenario run used three real reference documents and recorded:

- Cold Sentence-BERT/model-start scenario: 122.8027 seconds
- Warm completely/near-duplicate/paraphrase analyses: approximately 0.9–1.15 seconds
- Cold peak traced memory: 260.09 MiB
- Warm peak traced memory: approximately 0.10–0.12 MiB
- Candidate passage count per scenario: 3

The saved classifier test evaluation measured:

| Model/test set | Accuracy | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Plagiarism / 1,434 rows | 0.9686 | 0.9786 | 0.9582 | 0.9683 | `[[702, 15], [30, 687]]` |
| Paraphrase / 870 MRPC rows | 0.7517 | 0.8111 | 0.8222 | 0.8166 | `[[173, 112], [104, 481]]` |

The complete combined paraphrase test file contains 1,972 rows, including 1,102 Webis-CPC-11 rows for which this MRPC-trained bundle is not the matching evaluation domain. The matching MRPC-only metrics exactly reproduce the values in the saved bundle configuration.

## Leakage and label checks

The combined split audit found:

- Plagiarism: 9,558 rows, zero group, normalized text A, normalized text B, and document-ID overlap across train/validation/test
- Paraphrase: 13,146 rows, zero group, normalized text A, normalized text B, and document-ID overlap across train/validation/test
- Plagiarism labels are balanced and consistently named
- Paraphrase labels are consistently named as `non_paraphrase` or `paraphrase`

## Bugs found and fixed

1. **PDF report generation was missing.**
   - Fixed: added real ReportLab PDF generation and PDF download controls.

2. **ReportLab style mismatch produced a PDF crash.**
   - Found: `Subtitle` was not available in the installed ReportLab style sheet.
   - Fixed: replaced it with a defined `ReportSubtitle` style.

3. **Sentence splitting did not preserve some paragraph boundaries consistently.**
   - Fixed: paragraph boundaries are split before sentence punctuation, with common abbreviations merged appropriately.

4. **Reference and analysis database access lacked one consolidated startup error boundary.**
   - Fixed: SQLite initialization and reads now stop the app with a visible database error instead of failing later.

5. **Corrupt or incomplete model bundles could fail ambiguously.**
   - Fixed: model loading now raises a clear bundle-specific error and validates required bundle keys.

## Passed test categories

- Dataset cleaning and leak-free splitting
- MinHash, exact Jaccard, LSH, benchmark, and threshold behavior
- Lexical and exact feature behavior
- Classifier training and prediction invariants
- Saved model bundle loading
- Sentence-BERT embeddings and ranking
- PDF, DOCX, and TXT extraction
- Invalid/empty/unsupported/oversized/unextractable upload errors
- Retention consent and sensitive-text persistence behavior
- HTML and PDF report generation
- Streamlit startup and HTTP availability

## Remaining limitations

- Scanned PDFs without a text layer are not OCR-processed.
- Cold first-time Sentence-BERT startup can take several minutes depending on model cache/network conditions.
- Paraphrase and plagiarism classifications are screening indicators, not legal or definitive academic findings.
- LSH candidate retrieval is intentionally approximate and is supplemented by bounded lexical ranking.
- The app should be protected by the operating system/account and database permissions for institutional use.
- Database and report downloads are local-process features; no external authentication or remote deployment setup is included.
