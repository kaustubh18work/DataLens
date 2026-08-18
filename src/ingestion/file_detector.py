from pathlib import Path

# Structured/tabular formats supported by the DataLens ingestion pipeline.
SUPPORTED = {
    # Delimited text
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "text",

    # Excel
    ".xlsx": "excel",
    ".xls": "excel",
    ".xlsm": "excel",
    ".xlsb": "excel",

    # OpenDocument
    ".ods": "ods",

    # Other structured formats
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",

    # Documents
    ".pdf": "pdf",
}


def detect_file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED:
        raise ValueError(
            f"Unsupported file type: {suffix or '[no extension]'}"
        )

    return SUPPORTED[suffix]
