"""Focused tests for document handling, analysis categories, and privacy persistence."""

from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from docx import Document

from database.database import (
    get_analysis_details,
    get_reference_documents,
    save_analysis,
    seed_module1_reference_documents,
)
from reports.report_generator import generate_html_report, generate_pdf_report
from src.extraction import extract_text, validate_upload
from src.integration import analyze_essay, load_available_models
from src.preprocessing import split_sentences
from src.semantic_detection import FEATURE_COLUMNS
from src.similarity import calculate_similarity_dataframe


def _make_text_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


class TestDocumentExtraction(unittest.TestCase):
    def test_extracts_txt_docx_and_pdf(self) -> None:
        self.assertEqual(extract_text(b"\xef\xbb\xbfHello text", "essay.txt"), "Hello text")

        document = Document()
        document.add_paragraph("DOCX extraction content.")
        docx_bytes = BytesIO()
        document.save(docx_bytes)
        self.assertIn(
            "DOCX extraction content.",
            extract_text(docx_bytes.getvalue(), "essay.docx"),
        )

        pdf_text = extract_text(_make_text_pdf("PDF extraction content"), "essay.pdf")
        self.assertIn("PDF extraction content", pdf_text)

    def test_rejects_empty_oversized_invalid_and_unextractable_uploads(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_upload("empty.txt", 0)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_upload("essay.exe", 10)
        with self.assertRaisesRegex(ValueError, "upload limit"):
            validate_upload("large.txt", 11, max_file_size=10)
        with self.assertRaisesRegex(ValueError, "extractable text"):
            extract_text(b" \n ", "empty.txt")
        with self.assertRaisesRegex(ValueError, "Could not extract"):
            extract_text(b"not a pdf", "invalid.pdf")
        with self.assertRaisesRegex(ValueError, "binary content"):
            extract_text(b"\x00\x01binary", "binary.txt")
        self.assertEqual(extract_text(b"Caf\xe9 essay text", "win1252.txt"), "Café essay text")


class TestAnalysisIntegration(unittest.TestCase):
    def test_sentence_split_handles_paragraph_boundaries_and_abbreviations(self) -> None:
        self.assertEqual(
            split_sentences("Dr. Smith arrived.\nThe next sentence began."),
            ["Dr. Smith arrived.", "The next sentence began."],
        )

    def test_exact_paraphrase_and_original_examples(self) -> None:
        exact = "This sentence is copied exactly from the reference for matching."
        reference_paraphrase = (
            "A canine runs swiftly over a grassy field each morning."
        )
        paraphrase = "A dog sprints quickly across the lawn every day."
        original = "Quantum physics examines distant stars and cosmic energy."
        references = [
            {"id": "exact", "filename": "exact.txt", "content": exact},
            {
                "id": "paraphrase",
                "filename": "paraphrase.txt",
                "content": reference_paraphrase,
            },
        ]
        def fake_features(pairs, **kwargs):
            del kwargs
            rows = []
            for submitted, source in pairs:
                if submitted == paraphrase and source == reference_paraphrase:
                    values = [0.12, 0.10, 0.08, 0.86, 0.0]
                elif submitted == exact and source == exact:
                    values = [1.0, 0.95, 0.94, 0.99, 1.0]
                else:
                    values = [0.0, 0.0, 0.0, 0.05, 0.0]
                rows.append(dict(zip(FEATURE_COLUMNS, values)))
            return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

        with patch("src.integration.extract_pair_features", side_effect=fake_features):
            result = analyze_essay(
                f"{exact} {paraphrase} {original}",
                references,
                model_bundles={},
            )

        by_sentence = {
            item["submitted_sentence"]: item for item in result["sentences"]
        }
        self.assertEqual(by_sentence[exact]["category"], "exact match")
        self.assertEqual(by_sentence[paraphrase]["category"], "potential paraphrase")
        self.assertEqual(by_sentence[original]["category"], "no significant match")
        self.assertEqual(result["summary"]["suspicious_count"], 2)
        self.assertLessEqual(result["summary"]["overall_similarity_indicator"], 100)

    def test_essay_text_is_not_persisted_without_consent(self) -> None:
        analysis = {
            "summary": {
                "overall_similarity_indicator": 10.0,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
            },
            "sentences": [
                {
                    "sentence_index": 0,
                    "submitted_sentence": "Sensitive sentence text.",
                    "matched_passage": "Reference passage.",
                    "reference_id": "ref-1",
                    "reference_name": "source.txt",
                    "category": "exact match",
                    "similarity_measurements": {"sbert_similarity": 1.0},
                    "classifier_predictions": {},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.sqlite3"
            analysis_id = save_analysis(
                "essay.txt",
                "txt",
                24,
                analysis,
                essay_text="Sensitive sentence text.",
                retain_content=False,
                db_path=db_path,
            )
            details = get_analysis_details(analysis_id, db_path)
            assert details is not None
            self.assertIsNone(details["essay_text"])
            self.assertIsNone(details["document_sha256"])
            self.assertIsNone(details["results"][0]["submitted_sentence"])
            self.assertIsNone(details["results"][0]["matched_passage"])

            retained_id = save_analysis(
                "essay.txt",
                "txt",
                24,
                analysis,
                essay_text="Sensitive sentence text.",
                retain_content=True,
                db_path=db_path,
            )
            retained = get_analysis_details(retained_id, db_path)
            assert retained is not None
            self.assertEqual(retained["essay_text"], "Sensitive sentence text.")
            self.assertEqual(
                retained["results"][0]["submitted_sentence"],
                "Sensitive sentence text.",
            )

    def test_html_report_escapes_uploaded_and_reference_text(self) -> None:
        analysis = {
            "summary": {
                "overall_similarity_indicator": 100.0,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
                "model_flagged_count": 0,
                "scoring_method": "Suspicious-text coverage indicator.",
            },
            "sentences": [
                {
                    "submitted_sentence": "<script>alert(1)</script>",
                    "matched_passage": "<b>source</b>",
                    "reference_name": "source & notes.txt",
                    "category": "exact match",
                    "similarity_measurements": {"sbert_similarity": 1.0},
                }
            ],
        }
        report = generate_html_report("<essay>.txt", analysis)
        self.assertIn("&lt;script&gt;", report)
        self.assertIn("source &amp; notes.txt", report)
        self.assertNotIn("<script>alert(1)</script>", report)

    def test_html_report_highlights_suspicious_essay_text(self) -> None:
        analysis = {
            "summary": {
                "overall_similarity_indicator": 100.0,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
                "model_flagged_count": 0,
                "scoring_method": "Suspicious-text coverage indicator.",
            },
            "sentences": [
                {
                    "submitted_sentence": "Copied sentence.",
                    "matched_passage": "Copied sentence.",
                    "reference_name": "source.txt",
                    "category": "exact match",
                    "similarity_measurements": {"exact_match_indicator": 1.0},
                }
            ],
        }
        report = generate_html_report(
            "essay.txt",
            analysis,
            essay_text="Copied sentence. Original sentence.",
        )
        self.assertIn("<mark>Copied sentence.</mark>", report)

    def test_pdf_report_is_generated_as_a_pdf_document(self) -> None:
        analysis = {
            "summary": {
                "overall_similarity_indicator": 100.0,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
                "model_flagged_count": 0,
                "scoring_method": "Suspicious-text coverage indicator.",
            },
            "sentences": [
                {
                    "submitted_sentence": "Copied sentence.",
                    "matched_passage": "Copied sentence.",
                    "reference_name": "source.txt",
                    "category": "exact match",
                    "similarity_measurements": {"exact_match_indicator": 1.0},
                }
            ],
        }
        pdf_bytes = generate_pdf_report(
            "essay.txt",
            analysis,
            essay_text="Copied sentence.",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 500)


class TestEndToEndModuleIntegration(unittest.TestCase):
    """End-to-end integration tests across Module 1-5 without mocks."""

    def test_similarity_module_bridge(self) -> None:
        df = calculate_similarity_dataframe(
            [
                ("Machine learning analyzes text data.", "Machine learning analyzes text data."),
                ("Machine learning analyzes text data.", "Astronomy studies distant stars."),
            ]
        )
        self.assertEqual(list(df.columns), ["word_ngram_similarity", "tfidf_cosine_similarity"])
        self.assertGreater(df.iloc[0]["word_ngram_similarity"], df.iloc[1]["word_ngram_similarity"])

    def test_module1_database_seeding_is_idempotent(self) -> None:
        csv_path = Path("datasets/processed/plagiarism_train.csv")
        if not csv_path.exists():
            self.skipTest("Module 1 plagiarism_train.csv not found.")
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "seed.sqlite3"
            res1 = seed_module1_reference_documents(limit=5, source_csv=csv_path, db_path=db_path)
            res2 = seed_module1_reference_documents(limit=5, source_csv=csv_path, db_path=db_path)
            self.assertEqual(res1["inserted"], 5)
            self.assertEqual(res2["inserted"], 0)
            self.assertEqual(res2["total_references"], 5)
            self.assertEqual(len(get_reference_documents(db_path=db_path)), 5)

    def test_real_end_to_end_pipeline_with_saved_models(self) -> None:
        bundles = load_available_models()
        if "plagiarism_classifier" not in bundles or "paraphrase_classifier" not in bundles:
            self.skipTest("Saved model bundles not available.")
        refs = [
            {
                "id": "ref-1",
                "filename": "ai_overview.txt",
                "content": (
                    "Locality sensitive hashing accelerates near-duplicate retrieval across "
                    "large document collections without scanning every reference pair."
                ),
            },
            {
                "id": "ref-2",
                "filename": "climate_notes.txt",
                "content": "Coastal ecosystems protect shorelines against severe tropical storms.",
            },
        ]
        essay = (
            "Locality sensitive hashing accelerates near-duplicate retrieval across "
            "large document collections without scanning every reference pair. "
            "Marine habitats near coastlines shield beaches from intense ocean storms. "
            "Classical guitar music evolved across nineteenth century Spain."
        )
        res = analyze_essay(essay, refs, model_bundles=bundles)
        self.assertEqual(res["reference_document_count"], 2)
        self.assertIn("retrieval_stats", res)
        self.assertIn("processing_time_sec", res)
        self.assertEqual(res["sentences"][0]["category"], "exact match")
        self.assertIn(
            res["sentences"][1]["category"],
            {"potential paraphrase", "model-flagged similarity"},
        )
        self.assertEqual(res["sentences"][2]["category"], "no significant match")

    def test_streamlit_app_renders_cleanly_via_apptest(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parents[1] / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual([t.value for t in at.title], ["PlagiSense AI"])
        self.assertEqual(list(at.error), [])

        with patch("src.integration.load_available_models", side_effect=RuntimeError("Corrupt bundle")):
            at_err = AppTest.from_file(app_path, default_timeout=30).run()
            self.assertFalse(at_err.exception)

    def test_streamlit_end_to_end_upload_analyze_and_reports(self) -> None:
        from streamlit.testing.v1 import AppTest
        from database.database import save_reference_document

        app_path = str(Path(__file__).resolve().parents[1] / "app.py")
        copied = "Locality sensitive hashing accelerates near-duplicate retrieval across large document collections."
        paraphrase = "A dog sprints quickly across a green lawn every morning."
        original = "Quantum electrodynamics explains photon interactions mathematically."
        dog_ref = "A canine runs swiftly over a grassy field each morning."

        def fake_features(pairs, **kwargs):
            del kwargs
            rows = []
            for s, r in pairs:
                if s == copied and r == copied:
                    vals = [1.0, 0.98, 0.98, 0.99, 1.0]
                elif s == paraphrase and "canine" in r:
                    vals = [0.15, 0.12, 0.10, 0.85, 0.0]
                else:
                    vals = [0.02, 0.0, 0.01, 0.05, 0.0]
                rows.append(dict(zip(FEATURE_COLUMNS, vals)))
            return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "ui.sqlite3"
            save_reference_document("lsh_ref.txt", "txt", len(copied), copied, db_path=tmp_db)
            save_reference_document("dog_ref.txt", "txt", len(dog_ref), dog_ref, db_path=tmp_db)
            with (
                patch("database.database.DEFAULT_DATABASE_PATH", tmp_db),
                patch("src.integration.extract_pair_features", side_effect=fake_features),
            ):
                at = AppTest.from_file(app_path, default_timeout=30).run()
                self.assertFalse(at.exception)
                essay_bytes = f"{copied} {paraphrase} {original}".encode("utf-8")
                at.get("file_uploader")[0].upload("sample_essay.txt", essay_bytes).run()
                self.assertFalse(at.exception)
                at.button(key="analyze_essay_button").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Analysis complete" in s.value for s in at.success))
                self.assertEqual(len(at.get("download_button")), 2)
