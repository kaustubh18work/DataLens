from __future__ import annotations

from pathlib import Path

ALLOWED_EXTENSIONS = {
    # Delimited text
    ".csv",
    ".tsv",
    ".txt",

    # Excel
    ".xlsx",
    ".xls",
    ".xlsm",
    ".xlsb",

    # OpenDocument
    ".ods",

    # Structured data
    ".json",
    ".jsonl",
    ".ndjson",
    ".parquet",

    # Documents
    ".pdf",
}

MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def validate_upload(filename: str, size: int) -> None:
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type: {suffix or '[no extension]'}. "
            f"Supported formats: {allowed}"
        )

    if size > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB "
            "upload limit."
        )
