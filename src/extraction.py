"""Validated text extraction for PDF, DOCX, and plain-text essays."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
DEFAULT_MAX_FILE_SIZE = 20 * 1024 * 1024


def validate_upload(
    filename: str,
    file_size: int,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
) -> str:
    """Validate an uploaded file and return its normalized extension."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX, or TXT file.")
    if file_size <= 0:
        raise ValueError("The uploaded file is empty.")
    if file_size > max_file_size:
        limit_mb = max_file_size / (1024 * 1024)
        raise ValueError(f"File exceeds the {limit_mb:g} MB upload limit.")
    return extension


def extract_text(
    file_data: bytes | bytearray | BinaryIO | str | Path,
    filename: str | None = None,
    *,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
) -> str:
    """Extract text from bytes, a binary stream, or a file path."""
    if isinstance(file_data, (str, Path)):
        path = Path(file_data)
        if filename is None:
            filename = path.name
        validate_upload(filename, path.stat().st_size, max_file_size)
        data = path.read_bytes()
    elif isinstance(file_data, (bytes, bytearray)):
        data = bytes(file_data)
    else:
        if filename is None:
            raise ValueError("A filename with a supported extension is required.")
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            validate_upload(filename, 1, max_file_size)
        data = file_data.read(max_file_size + 1)
        if not isinstance(data, bytes):
            raise ValueError("The uploaded file stream must contain bytes.")

    if filename is None:
        raise ValueError("A filename with a supported extension is required.")
    extension = validate_upload(filename, len(data), max_file_size)

    parser_errors: tuple[type[Exception], ...] = ()
    if extension == ".docx":
        try:
            from docx.opc.exceptions import PackageNotFoundError
        except ImportError as exc:
            raise RuntimeError(f"Missing document reader dependency: {exc}") from exc
        parser_errors = (PackageNotFoundError,)
    elif extension == ".pdf":
        try:
            from PyPDF2.errors import PdfReadError
        except ImportError as exc:
            raise RuntimeError(f"Missing document reader dependency: {exc}") from exc
        parser_errors = (PdfReadError,)

    try:
        if extension == ".txt":
            if b"\x00" in data:
                raise ValueError(f"Could not read {filename}: binary content is not valid text.")
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252")
        elif extension == ".docx":
            from docx import Document

            document = Document(BytesIO(data))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            paragraphs.extend(
                cell.text
                for table in document.tables
                for row in table.rows
                for cell in row.cells
            )
            text = "\n".join(paragraphs)
        else:
            from PyPDF2 import PdfReader

            reader = PdfReader(BytesIO(data), strict=False)
            if reader.is_encrypted:
                decrypted = reader.decrypt("")
                if not decrypted:
                    raise ValueError("The PDF is encrypted and cannot be read.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except (UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Could not read {filename}: {exc}") from exc
    except ValueError:
        raise
    except BadZipFile as exc:
        raise ValueError(
            f"Could not extract text from {filename}: the file is corrupt."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(f"Missing document reader dependency: {exc}") from exc
    except parser_errors as exc:
        raise ValueError(f"Could not extract text from {filename}: {exc}") from exc

    if not text.strip():
        raise ValueError(
            "No extractable text was found. The document may be empty or scanned; "
            "OCR is not supported."
        )
    return text.strip()
