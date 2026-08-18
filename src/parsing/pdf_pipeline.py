from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re
import pandas as pd


@dataclass
class PDFExtractionResult:
    text: str
    tables: list[pd.DataFrame]
    pages: int
    extraction_mode: str
    warnings: list[str]


def extract_pdf(file_bytes: bytes) -> PDFExtractionResult:
    """
    Production-oriented PDF routing:
    1. Extract native text with PyMuPDF.
    2. Attempt table extraction with pdfplumber.
    3. Flag image-only PDFs for OCR rather than silently returning empty data.
    """
    import pymupdf

    warnings = []
    document = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages = len(document)
    text = "\n".join(page.get_text("text") for page in document)

    tables: list[pd.DataFrame] = []
    try:
        import pdfplumber
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                for table in page.extract_tables() or []:
                    if table and len(table) >= 2:
                        header = [
                            str(x).strip() if x is not None else f"column_{i}"
                            for i, x in enumerate(table[0])
                        ]
                        body = table[1:]
                        frame = pd.DataFrame(body, columns=header)
                        frame = frame.dropna(how="all")
                        if not frame.empty:
                            tables.append(frame)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        warnings.append(f"Native PDF table extraction failed: {exc}")

    if not text.strip():
        extraction_mode = "image_only_candidate"
        warnings.append(
            "No native text detected. OCR should be routed through an approved OCR engine."
        )
    elif tables:
        extraction_mode = "native_text_and_tables"
    else:
        extraction_mode = "native_text"

    return PDFExtractionResult(
        text=text,
        tables=tables,
        pages=pages,
        extraction_mode=extraction_mode,
        warnings=warnings,
    )


def tables_to_dataframe(tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not tables:
        return pd.DataFrame()

    normalized = []
    for table in tables:
        frame = table.copy()
        frame.columns = [
            re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", str(c))).strip("_")
            or f"column_{i}"
            for i, c in enumerate(frame.columns)
        ]
        normalized.append(frame)

    # Align schemas before concatenation.
    return pd.concat(normalized, ignore_index=True, sort=False)
