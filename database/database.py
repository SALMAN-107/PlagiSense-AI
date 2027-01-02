"""SQLite persistence for analysis metadata, results, and reference documents."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_DATABASE_PATH = Path(__file__).resolve().with_name("plagisense.sqlite3")
DEFAULT_MODULE1_REFERENCE_CSV = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "processed"
    / "plagiarism_train.csv"
)


def _database_path(db_path: str | Path | None) -> Path:
    return Path(db_path) if db_path is not None else DEFAULT_DATABASE_PATH


def _connect(db_path: str | Path | None) -> sqlite3.Connection:
    """Open SQLite with referential integrity enforced for this connection."""
    connection = sqlite3.connect(_database_path(db_path))
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: str | Path | None = None) -> None:
    """Create the database tables if they do not already exist."""
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS reference_documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                content TEXT NOT NULL,
                content_sha256 TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                overall_similarity_indicator REAL NOT NULL,
                suspicious_count INTEGER NOT NULL,
                exact_match_count INTEGER NOT NULL,
                near_duplicate_count INTEGER NOT NULL,
                potential_paraphrase_count INTEGER NOT NULL,
                model_flagged_count INTEGER NOT NULL,
                document_sha256 TEXT,
                retained_content INTEGER NOT NULL,
                essay_text TEXT
            );
            CREATE TABLE IF NOT EXISTS analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL REFERENCES analysis_history(id) ON DELETE CASCADE,
                sentence_index INTEGER NOT NULL,
                submitted_sentence TEXT,
                matched_passage TEXT,
                reference_id TEXT,
                reference_name TEXT,
                category TEXT NOT NULL,
                similarity_json TEXT NOT NULL,
                classifier_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_analysis_created_at
                ON analysis_history(created_at);
            CREATE INDEX IF NOT EXISTS idx_analysis_results_analysis_id
                ON analysis_results(analysis_id);
            """
        )


def save_reference_document(
    filename: str,
    file_type: str,
    file_size: int,
    content: str,
    db_path: str | Path | None = None,
) -> str:
    """Store an extracted reference document and return its stable record ID."""
    initialize_database(db_path)
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    document_id = uuid.uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO reference_documents
                (id, filename, file_type, file_size, content, content_sha256, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                file_type,
                file_size,
                content,
                content_hash,
                timestamp,
            ),
        )
        row = connection.execute(
            "SELECT id FROM reference_documents WHERE content_sha256 = ?",
            (content_hash,),
        ).fetchone()
    if row is None:
        raise sqlite3.DatabaseError("Reference document could not be saved.")
    return str(row[0])


def get_reference_documents(
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return reference documents including their text for in-memory analysis."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, filename, file_type, file_size, content, created_at
            FROM reference_documents ORDER BY created_at, filename
            """
        ).fetchall()
    return [dict(row) for row in rows]


def delete_reference_document(
    document_id: str,
    db_path: str | Path | None = None,
) -> bool:
    """Delete one reference record by ID."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM reference_documents WHERE id = ?", (document_id,)
        )
    return cursor.rowcount > 0


def save_analysis(
    filename: str,
    file_type: str,
    file_size: int,
    analysis: Mapping[str, Any],
    *,
    essay_text: str,
    retain_content: bool = False,
    db_path: str | Path | None = None,
) -> int:
    """Persist analysis measurements and optionally retain uploaded essay content."""
    initialize_database(db_path)
    summary = analysis["summary"]
    results: Sequence[Mapping[str, Any]] = analysis["sentences"]
    timestamp = datetime.now(timezone.utc).isoformat()
    document_hash = (
        hashlib.sha256(essay_text.encode("utf-8")).hexdigest()
        if retain_content
        else None
    )
    retained_text = essay_text if retain_content else None
    with closing(_connect(db_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO analysis_history (
                filename, file_type, file_size, created_at,
                overall_similarity_indicator, suspicious_count, exact_match_count,
                near_duplicate_count, potential_paraphrase_count, model_flagged_count,
                document_sha256, retained_content, essay_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                file_type,
                file_size,
                timestamp,
                summary["overall_similarity_indicator"],
                summary["suspicious_count"],
                summary["exact_match_count"],
                summary["near_duplicate_count"],
                summary["potential_paraphrase_count"],
                summary.get("model_flagged_count", 0),
                document_hash,
                int(retain_content),
                retained_text,
            ),
        )
        analysis_id = int(cursor.lastrowid)
        connection.executemany(
            """
            INSERT INTO analysis_results (
                analysis_id, sentence_index, submitted_sentence, matched_passage,
                reference_id, reference_name, category, similarity_json, classifier_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    analysis_id,
                    int(result["sentence_index"]),
                    (
                        str(result["submitted_sentence"])
                        if retain_content
                        else None
                    ),
                    (result.get("matched_passage") or None) if retain_content else None,
                    result.get("reference_id"),
                    result.get("reference_name"),
                    str(result["category"]),
                    json.dumps(result.get("similarity_measurements", {})),
                    json.dumps(result.get("classifier_predictions", {})),
                )
                for result in results
            ],
        )
    return analysis_id


def get_analysis_history(
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent analysis metadata without essay contents."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, filename, file_type, file_size, created_at,
                   overall_similarity_indicator, suspicious_count,
                   exact_match_count, near_duplicate_count,
                   potential_paraphrase_count, model_flagged_count, retained_content
            FROM analysis_history ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_analysis_count(db_path: str | Path | None = None) -> int:
    """Return the total number of saved analyses, independent of history page size."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        row = connection.execute("SELECT COUNT(*) FROM analysis_history").fetchone()
    return int(row[0]) if row else 0


def delete_analysis(
    analysis_id: int,
    db_path: str | Path | None = None,
) -> bool:
    """Delete one analysis and its sentence results in a single transaction."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        # Explicit child deletion also cleans databases created before FK enforcement.
        connection.execute(
            "DELETE FROM analysis_results WHERE analysis_id = ?", (analysis_id,)
        )
        cursor = connection.execute(
            "DELETE FROM analysis_history WHERE id = ?", (analysis_id,)
        )
    return cursor.rowcount > 0


def clear_analysis_history(db_path: str | Path | None = None) -> int:
    """Delete analysis rows/results while preserving reference documents and models."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("DELETE FROM analysis_results")
        cursor = connection.execute("DELETE FROM analysis_history")
    return max(cursor.rowcount, 0)


def get_analysis_details(
    analysis_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return a stored analysis and results, including essay text only if consented."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        analysis_row = connection.execute(
            "SELECT * FROM analysis_history WHERE id = ?", (analysis_id,)
        ).fetchone()
        if analysis_row is None:
            return None
        result_rows = connection.execute(
            "SELECT * FROM analysis_results WHERE analysis_id = ? ORDER BY sentence_index",
            (analysis_id,),
        ).fetchall()
    analysis = dict(analysis_row)
    for row in result_rows:
        result = dict(row)
        result["similarity_measurements"] = json.loads(result.pop("similarity_json"))
        result["classifier_predictions"] = json.loads(result.pop("classifier_json"))
        analysis.setdefault("results", []).append(result)
    return analysis


def seed_module1_reference_documents(
    *,
    limit: int = 25,
    source_csv: str | Path | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load real Module 1 PAN-PC-11 training reference documents into SQLite idempotently."""
    import pandas as pd

    csv_path = Path(source_csv) if source_csv is not None else DEFAULT_MODULE1_REFERENCE_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Module 1 reference dataset is missing at {csv_path}. "
            "Restore the processed dataset with Git LFS (git lfs install, then git lfs pull), "
            "or generate it by running the Module 1 dataset pipeline."
        )
    with csv_path.open("rb") as dataset_file:
        header = dataset_file.read(256)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise FileNotFoundError(
            f"{csv_path} is only a Git LFS pointer, not the actual CSV data. "
            "From the repository root run: git lfs install && git lfs pull. "
            "Do not open the pointer file as a CSV."
        )
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    initialize_database(db_path)
    df = pd.read_csv(csv_path, usecols=["source_doc_id", "text_a", "label"])
    # Prefer verified plagiarism source passages first so realistic test matches exist
    df = df.sort_values(by=["label", "source_doc_id"], ascending=[False, True])

    grouped: dict[str, list[str]] = {}
    for row in df.itertuples(index=False):
        doc_id = str(row.source_doc_id).strip()
        text = str(row.text_a).strip()
        if not doc_id or not text:
            continue
        if doc_id not in grouped:
            if len(grouped) >= limit:
                continue
            grouped[doc_id] = []
        if text not in grouped[doc_id]:
            grouped[doc_id].append(text)

    inserted = 0
    timestamp = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as connection, connection:
        for doc_id, passages in grouped.items():
            combined_text = "\n\n".join(passages)
            content_bytes = combined_text.encode("utf-8")
            content_hash = hashlib.sha256(content_bytes).hexdigest()
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO reference_documents
                    (id, filename, file_type, file_size, content, content_sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    doc_id,
                    "txt",
                    len(content_bytes),
                    combined_text,
                    content_hash,
                    timestamp,
                ),
            )
            inserted += max(cursor.rowcount, 0)
        total = int(
            connection.execute("SELECT COUNT(*) FROM reference_documents").fetchone()[0]
        )

    return {
        "inserted": inserted,
        "total_references": total,
        "source_csv": str(csv_path),
    }
