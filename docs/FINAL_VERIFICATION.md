# Final project verification — PlagiSense AI

**Verification date:** 2027-01-02  
**Repository:** https://github.com/SALMAN-107/PlagiSense-AI  
**Documentation branch:** `docs/final-project-verification`

## 1. Scope and method

This report distinguishes three kinds of evidence:

1. **Current GitHub Actions evidence:** tests executed by the core regression workflow on the safe-history-management pull request.
2. **Previously recorded project QA evidence:** the committed `reports/QA_REPORT.md`, which documents a broader local run including Streamlit startup and end-to-end scenarios.
3. **Source inspection:** current main-branch source, workflow configuration, test definitions, saved model evaluation CSV, and dataset summary.

A live local environment was not available in this verification pass. Therefore, the application was not freshly launched here, the full `unittest discover` suite was not rerun locally, and no new model training or benchmark was performed. Do not interpret this report as a fresh manual acceptance test of every UI interaction.

## 2. Current CI result

The GitHub Actions run for safe history management completed successfully:

- Run: [53270609654](https://github.com/SALMAN-107/PlagiSense-AI/actions/runs/53270609654)
- Job: `focused-regressions`
- Python: 3.11
- Compile step: passed
- All 10 focused test commands: completed successfully
- Test totals from job logs: **35 passed, 1 skipped** (36 discovered/executed test cases)
- The skipped case is the Sentence-Transformers embedding integration test because `sentence-transformers` was not installed in the focused CI dependency set. Saved classifier bundle loading/prediction passed separately.

The workflow covers preprocessing, report highlighting, database history count, safe history deletion, LFS diagnostics, hybrid retrieval, dataset preparation, MinHash/LSH, classifier and saved-bundle behavior, and evaluation-summary safeguards.

## 3. Verification matrix

| Requested area | Evidence available | Status / qualification |
|---|---|---|
| Application startup | `reports/QA_REPORT.md` records Streamlit returning HTTP 200 on localhost | **Previously verified.** Not freshly launched in this pass. |
| Database operations | Core CI: history count regression and six history-deletion tests; QA report records persistence and consent tests | **Automated regression evidence passed.** Covers transactions, associated result cleanup, empty history, rollback, reference preservation, and count behavior. |
| Document extraction | QA report records PDF/DOCX/TXT extraction and invalid/empty/oversized handling; current test source includes these cases | **Previously verified in local QA.** The broad extraction integration test is not one of the focused CI commands. |
| Plagiarism detection | QA report's end-to-end scenarios; MinHash/LSH and hybrid retrieval regression suites pass in CI | **Evidence available.** Not a fresh run on a new corpus in this pass. |
| Paraphrase detection | QA report records paraphrase scenario; classifier training/prediction and saved bundles pass in CI | **Evidence available.** SBERT-only CI integration test is skipped due to missing dependency. |
| HTML/PDF reports | Three report-highlighting tests pass in CI; QA report records HTML escaping and PDF generation | **Automated evidence passed.** |
| History management | Six deletion tests pass in CI; tests verify individual/bulk deletion, empty DB, rollback, count, referential integrity, consent policy, and reference preservation | **Verified by CI.** |
| Model loading | Saved plagiarism/paraphrase bundles exist and saved-bundle prediction test passes in CI | **Verified for saved bundles.** SBERT model download/load is environment-dependent; one direct embedding test was skipped in CI. |
| Dataset integrity / LFS | Dataset artifact integrity test and LFS-pointer diagnostic test pass in CI | **Focused evidence passed.** Actual LFS objects still require an LFS-enabled clone/pull. |
| GitHub Actions | Run 53270609654 completed successfully | **Passed for the focused regression workflow.** |
| Internet Search | Current source files remain present: `online_search.py`, `academic_search.py`, `web_search.py`, `source_fetcher.py`, and `web_comparison.py` | **Preserved.** The focused CI workflow does not execute dedicated live provider tests; external API behavior still depends on credentials/network/provider limits. |

The broader previously committed QA report records **23 tests passed, 0 failed**, a local Streamlit HTTP 200 startup check, five real end-to-end scenarios, extraction, classifier, database, report, and model-bundle checks. That is historical evidence from the project's QA run, not a test count from the newer GitHub Actions run.

## 4. End-to-end scenarios in the recorded QA report

The recorded QA run reports these observed categories:

| Input scenario | Observed outcome |
|---|---|
| Completely copied text | Exact match |
| Slightly modified copied text | Potential paraphrase |
| Paraphrased text | Potential paraphrase |
| Unrelated text | No significant match |
| Technical original text | No significant match |

The recorded scenario run used three reference documents. The report records a cold model-start scenario of 122.8027 seconds and warm analyses of approximately 0.9–1.15 seconds. These are environment-specific observations, not guaranteed production latency.

## 5. Model evaluation results available in the repository

The saved-bundle QA table reports:

| Task / test cohort | Rows | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Plagiarism / PAN-PC-11 | 1,434 | 0.9686 | 0.9786 | 0.9582 | 0.9683 |
| Paraphrase / MRPC | 870 | 0.7517 | 0.8111 | 0.8222 | 0.8166 |

The separate `reports/module4_model_comparison.csv` records test F1 values:

| Task | Logistic Regression | Random Forest | SVM |
|---|---:|---:|---:|
| Paraphrase identification | 0.7863 | 0.7802 | 0.8166 |
| Plagiarism detection | 0.9666 | 0.9694 | 0.9696 |

These are two distinct recorded evaluation artifacts. The saved-bundle QA metrics do not exactly match the comparison CSV's experiment metrics. They are retained as separate snapshots; do not combine them or imply they were measured on the same execution. The paraphrase bundle's cited QA result is MRPC-only, not a score on the combined MRPC + Webis test set.

## 6. Original vs improved system

The available project history documents the following reliability improvements:

| Area | Original issue recorded in the repository history | Improved state evidenced in current source/tests |
|---|---|---|
| Sentence segmentation | Paragraph boundaries and lower-case sentence starts could be mishandled | Paragraph-aware segmentation and abbreviation/decimal regression coverage |
| Candidate retrieval | Partial LSH hits could omit lexically relevant candidates | Hybrid LSH plus lexical shortlist; regression tests cover partial-hit and small-library cases |
| Coverage calculation | Repeated detection rows could inflate the document-level coverage indicator | Unique flagged sentence text counted once and result bounded to 100% |
| Reports | PDF generation and sentence highlighting had defects | HTML/PDF generation, escaped text, PDF highlighting regression tests |
| History display | Sidebar total could be limited to the 50-row table window | Independent total-count query |
| History deletion | No safe individual or bulk history deletion | Confirmed deletion, transactional cleanup of sentence results, rollback tests, references preserved |
| Dataset loading | An LFS pointer could be mistaken for a CSV | Explicit pointer detection with Git LFS recovery instructions |
| Classifier training | Malformed splits/features could reach fitting | Binary labels, split sizes, both-class presence, and finite feature validation |

### Numerical comparison caveat

No controlled benchmark artifact records the original full application and improved full application running on the same fixed corpus, hardware, model cache, and settings. Consequently, **there is no defensible numerical before/after claim for overall accuracy, recall, runtime, or detection quality**. The metrics above describe the available model evaluation artifacts only. The improvements listed in the table are reliability and correctness changes supported by source/tests, not a claimed increase in model accuracy.

## 7. Pull request state and scope

The repository search on 2027-01-02 showed pull requests #1 through #5 closed and merged, including:

- [#4 — Fix hybrid retrieval when LSH returns incomplete candidates](https://github.com/SALMAN-107/PlagiSense-AI/pull/4)
- [#5 — Add safe analysis history management](https://github.com/SALMAN-107/PlagiSense-AI/pull/5)

The history-management changes are present on the current main branch. The Internet Search source modules remain in the repository and were not part of the history-management or hybrid-retrieval changes.

This documentation change is isolated on `docs/final-project-verification`. It has not been merged.

## 8. Remaining work before calling the project fully verified

1. Run the full local suite after installing every dependency:
   `python -m unittest discover -s tests -v`.
2. Perform a fresh local Streamlit smoke test using the current main branch and verify the visible upload, reference-library, Internet Search, reports, and history controls.
3. Run the SBERT embedding integration test in an environment with `sentence-transformers` installed and model weights cached/downloadable.
4. Test the optional online providers with valid credentials and network access; the current core CI does not test live external APIs.
5. If a formal before/after performance claim is required, define a fixed benchmark corpus, exact model versions, hardware, cold/warm cache conditions, and run both revisions under the same protocol.
6. Capture fresh UI screenshots with synthetic/sample documents and add them to the repository. The committed figures are analytical plots, not live UI screenshots.

## 9. Reproduce locally

From the repository root:

```bash
python -m pip install -r requirements.txt
git lfs install
git lfs pull
python -m compileall -q app.py src database reports
python -m unittest discover -s tests -v
streamlit run app.py
```

Open the local URL printed by Streamlit. The app normally uses `http://localhost:8501`. Keep API credentials out of Git and do not use private essays in public screenshots or test fixtures.
