"""Regression tests for uncapped analysis-history totals."""

import tempfile
import unittest
from pathlib import Path

from database.database import get_analysis_count, get_analysis_history, save_analysis


class TestAnalysisHistoryCount(unittest.TestCase):
    def test_total_count_is_not_limited_by_recent_history_window(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "history.sqlite3"
            analysis = {
                "summary": {
                    "overall_similarity_indicator": 0.0,
                    "suspicious_count": 0,
                    "exact_match_count": 0,
                    "near_duplicate_count": 0,
                    "potential_paraphrase_count": 0,
                    "model_flagged_count": 0,
                },
                "sentences": [],
            }
            for index in range(55):
                save_analysis(
                    f"essay_{index}.txt",
                    "txt",
                    10,
                    analysis,
                    essay_text="sample essay",
                    retain_content=False,
                    db_path=db_path,
                )

            self.assertEqual(get_analysis_count(db_path=db_path), 55)
            self.assertEqual(len(get_analysis_history(db_path=db_path)), 50)


if __name__ == "__main__":
    unittest.main()
