"""Regression tests for actionable Git LFS dataset diagnostics."""

import tempfile
import unittest
from pathlib import Path

from database.database import seed_module1_reference_documents


class TestDatasetLfsDiagnostics(unittest.TestCase):
    def test_lfs_pointer_is_not_mistaken_for_a_csv_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pointer = Path(temp_dir) / "plagiarism_train.csv"
            pointer.write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:" + "a" * 64 + "\n"
                "size 123456\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(FileNotFoundError, "git lfs pull"):
                seed_module1_reference_documents(
                    source_csv=pointer,
                    db_path=Path(temp_dir) / "test.sqlite3",
                )


if __name__ == "__main__":
    unittest.main()
