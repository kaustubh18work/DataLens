from __future__ import annotations

from typing import BinaryIO

import pandas as pd


def extract_pdf_text(file_obj: BinaryIO) -> str:
    """Extract text from a text-based PDF using PyMuPDF."""
    import pymupdf

    file_obj.seek(0)
    document = pymupdf.open(stream=file_obj.read(), filetype="pdf")
    return "\n".join(page.get_text() for page in document)


def extract_pdf_tables(file_obj: BinaryIO) -> list[pd.DataFrame]:
    """
    Best-effort PDF table extraction.

    Camelot is intentionally optional because table extraction support varies
    by PDF type and local system configuration.
    """
    try:
        import camelot
    except ImportError as exc:
        raise RuntimeError(
            "PDF table extraction requires the optional 'camelot-py' dependency."
        ) from exc

    file_obj.seek(0)
    data = file_obj.read()

    # Camelot primarily works with file paths, so use a temporary file.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(data)
        tmp.flush()
        tables = camelot.read_pdf(tmp.name, pages="all", flavor="stream")
        return [table.df for table in tables]
