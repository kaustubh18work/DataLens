from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd


CSV_ENCODINGS = (
    "utf-8-sig",
    "utf-8",
    "utf-16",
    "utf-32",
    "cp1252",
    "latin1",
)

CSV_SEPARATORS = (
    ",",
    ";",
    "\t",
    "|",
    ":",
)


def _rewind(file_obj: BinaryIO) -> None:
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)


def _read_bytes(file_obj: BinaryIO) -> bytes:
    _rewind(file_obj)
    raw = file_obj.read()

    if isinstance(raw, str):
        return raw.encode("utf-8")

    return raw


def _detect_encoding(raw: bytes) -> str:
    # BOM detection first.
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"

    if raw.startswith(b"\xff\xfe\x00\x00") or raw.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32"

    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return "utf-16"

    # UTF-8 is preferred when valid.
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass

    # Windows Excel exports are frequently cp1252.
    try:
        raw.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        pass

    return "latin1"


def _detect_separator(text: str) -> str:
    # Examine a bounded sample rather than the entire file.
    sample = "\n".join(text.splitlines()[:50])

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters="," + ";" + "\t" + "|" + ":",
        )
        return dialect.delimiter
    except csv.Error:
        pass

    # Deterministic fallback based on frequency.
    scores = {
        separator: sample.count(separator)
        for separator in CSV_SEPARATORS
    }

    best = max(scores, key=scores.get)

    return best if scores[best] > 0 else ","


def _load_delimited(raw: bytes) -> pd.DataFrame:
    encoding = _detect_encoding(raw)

    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        text = raw.decode("latin1")

    separator = _detect_separator(text)

    return pd.read_csv(
        BytesIO(text.encode("utf-8")),
        sep=separator,
        dtype=str,
        engine="python",
        encoding="utf-8",
        on_bad_lines="error",
    )


def _load_excel(raw: bytes) -> pd.DataFrame:
    # pandas chooses the correct engine based on file contents where
    # possible. Explicit fallbacks make legacy formats deterministic.
    attempts = [
        {"engine": None},
        {"engine": "openpyxl"},
        {"engine": "xlrd"},
        {"engine": "pyxlsb"},
    ]

    last_error = None

    for options in attempts:
        try:
            kwargs = {
                "dtype": object,
                "sheet_name": 0,
            }

            if options["engine"] is not None:
                kwargs["engine"] = options["engine"]

            return pd.read_excel(BytesIO(raw), **kwargs)

        except Exception as exc:
            last_error = exc

    raise ValueError(
        "Unable to read Excel workbook. "
        "For .xls use xlrd, .xlsb use pyxlsb, and "
        ".xlsx/.xlsm use openpyxl."
    ) from last_error


def _load_ods(raw: bytes) -> pd.DataFrame:
    try:
        return pd.read_excel(
            BytesIO(raw),
            engine="odf",
            dtype=object,
            sheet_name=0,
        )
    except Exception as exc:
        raise ValueError(
            "Unable to read ODS file. Make sure odfpy is installed."
        ) from exc


def _load_json(raw: bytes) -> pd.DataFrame:
    encoding = _detect_encoding(raw)

    try:
        data = json.loads(raw.decode(encoding))
    except UnicodeDecodeError:
        data = json.loads(raw.decode("latin1"))

    if isinstance(data, dict):
        # Common API format: {"data": [...records...]}
        if isinstance(data.get("data"), list):
            data = data["data"]

        return pd.json_normalize(data)

    if isinstance(data, list):
        return pd.json_normalize(data)

    raise ValueError(
        "JSON must contain an object or an array of records."
    )


def _load_jsonl(raw: bytes) -> pd.DataFrame:
    encoding = _detect_encoding(raw)

    lines = raw.decode(encoding).splitlines()

    records = []

    for line_number, line in enumerate(lines, start=1):
        line = line.strip()

        if not line:
            continue

        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSONL at line {line_number}: {exc}"
            ) from exc

    return pd.json_normalize(records)


def load_tabular_file(
    file_obj: BinaryIO,
    file_type: str,
) -> pd.DataFrame:
    """Load supported structured files into a pandas DataFrame."""

    raw = _read_bytes(file_obj)

    normalized_type = file_type.lower().strip()

    if normalized_type in {"csv", "tsv", "text"}:
        return _load_delimited(raw)

    if normalized_type == "excel":
        return _load_excel(raw)

    if normalized_type == "ods":
        return _load_ods(raw)

    if normalized_type == "json":
        return _load_json(raw)

    if normalized_type == "jsonl":
        return _load_jsonl(raw)

    if normalized_type == "parquet":
        return pd.read_parquet(BytesIO(raw))

    raise ValueError(
        f"Unsupported tabular file type: {file_type}"
    )


def load_local_file(path: str | Path) -> pd.DataFrame:
    """Convenience loader for local structured files."""

    path = Path(path)

    from src.ingestion.file_detector import detect_file_type

    file_type = detect_file_type(path.name)

    if file_type == "pdf":
        raise ValueError(
            "PDF is a document format and should use the PDF parser."
        )

    with path.open("rb") as file_obj:
        return load_tabular_file(file_obj, file_type)
