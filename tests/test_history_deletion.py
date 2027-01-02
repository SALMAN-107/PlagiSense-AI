"""Regression tests for safe individual and bulk analysis-history deletion."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from database.database import (
    clear_analysis_history,
    delete_analysis,
    get_analysis_count,
    get_analysis_details,
    get_analysis_history,
    get_reference_documents,
    initialize_database,
    save_analysis,
    save_reference_document,
)


class TestSafeHistoryDeletion(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "history.sqlite3"
        initialize_database(self.db_path)
        self.analysis = {
            "summary": {
                "overall_similarity_indicator": 12.5,
                "suspicious_count": 1,
                "exact_match_count": 1,
                "near_duplicate_count": 0,
                "potential_paraphrase_count": 0,
                "model_flagged_count": 0,
            },
            "sentences": [
                {
                    "sentence_index": 0,
                    "submitted_sentence": "A submitted sentence.",
                    "matched_passage": "A matching source sentence.",
                    "reference_id": "reference-1",
                    "reference_name": "source.txt",
                    "category": "exact match",
                    "similarity_measurements": {"exact_match_indicator": 1.0},
                    "classifier_predictions": {},
                }
            ],
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save(self, name="essay.txt", retain_content=True):
        return save_analysis(
            name,
            "txt",
            128,
            self.analysis,
            essay_text="A submitted sentence.",
            retain_content=retain_content,
            db_path=self.db_path,
        )

    def _table_counts(self):
        with sqlite3.connect(self.db_path) as connection:
            history = connection.execute(
                "SELECT COUNT(*) FROM analysis_history"
            ).fetchone()[0]
            results = connection.execute(
                "SELECT COUNT(*) FROM analysis_results"
            ).fetchone()[0]
            references = connection.execute(
                "SELECT COUNT(*) FROM reference_documents"
            ).fetchone()[0]
        return history, results, references

    def test_individual_delete_removes_parent_and_associated_results(self):
        first_id = self._save("first.txt")
        second_id = self._save("second.txt")

        self.assertTrue(delete_analysis(first_id, db_path=self.db_path))
        self.assertIsNone(get_analysis_details(first_id, db_path=self.db_path))
        self.assertIsNotNone(get_analysis_details(second_id, db_path=self.db_path))
        self.assertEqual(self._table_counts()[:2], (1, 1))
        self.assertEqual(get_analysis_count(db_path=self.db_path), 1)
        self.assertFalse(delete_analysis(first_id, db_path=self.db_path))

    def test_bulk_delete_clears_only_analysis_data_and_preserves_references(self):
        self._save("first.txt")
        self._save("second.txt", retain_content=False)
        reference_id = save_reference_document(
            "reference.txt", "txt", 20, "Reference text", db_path=self.db_path
        )

        self.assertEqual(clear_analysis_history(db_path=self.db_path), 2)
        self.assertEqual(get_analysis_count(db_path=self.db_path), 0)
        self.assertEqual(get_analysis_history(db_path=self.db_path), [])
        self.assertEqual(self._table_counts(), (0, 0, 1))
        self.assertEqual(get_reference_documents(db_path=self.db_path)[0]["id"], reference_id)

    def test_empty_database_deletions_are_safe(self):
        self.assertFalse(delete_analysis(12345, db_path=self.db_path))
        self.assertEqual(clear_analysis_history(db_path=self.db_path), 0)
        self.assertEqual(get_analysis_count(db_path=self.db_path), 0)

    def test_individual_delete_database_error_rolls_back_child_deletion(self):
        analysis_id = self._save()
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """CREATE TRIGGER block_history_delete
                   BEFORE DELETE ON analysis_history
                   BEGIN SELECT RAISE(ABORT, 'simulated database failure'); END"""
            )

        with self.assertRaises(sqlite3.IntegrityError):
            delete_analysis(analysis_id, db_path=self.db_path)

        self.assertEqual(self._table_counts()[:2], (1, 1))
        self.assertIsNotNone(get_analysis_details(analysis_id, db_path=self.db_path))

    def test_bulk_delete_database_error_rolls_back_all_rows(self):
        self._save("first.txt")
        self._save("second.txt")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """CREATE TRIGGER block_history_delete
                   BEFORE DELETE ON analysis_history
                   BEGIN SELECT RAISE(ABORT, 'simulated database failure'); END"""
            )

        with self.assertRaises(sqlite3.IntegrityError):
            clear_analysis_history(db_path=self.db_path)

        self.assertEqual(self._table_counts()[:2], (2, 2))
        self.assertEqual(get_analysis_count(db_path=self.db_path), 2)

    def test_foreign_key_integrity_and_nonconsented_text_policy_are_preserved(self):
        analysis_id = self._save(retain_content=False)
        details = get_analysis_details(analysis_id, db_path=self.db_path)
        self.assertEqual(details["retained_content"], 0)
        self.assertIsNone(details["essay_text"])
        self.assertIsNone(details["results"][0]["submitted_sentence"])

        with sqlite3.connect(self.db_path) as connection:
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
