from io import BytesIO

import pandas as pd

from src.ingestion.file_detector import detect_file_type
from src.ingestion.loaders import load_tabular_file


def test_file_detector_supports_all_tabular_extensions():
    expected = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".txt": "text",
        ".xlsx": "excel",
        ".xls": "excel",
        ".xlsm": "excel",
        ".xlsb": "excel",
        ".ods": "ods",
        ".json": "json",
        ".jsonl": "jsonl",
        ".ndjson": "jsonl",
        ".parquet": "parquet",
    }

    for extension, file_type in expected.items():
        assert detect_file_type("dataset" + extension) == file_type


def test_csv_utf8():
    raw = "Region,Product,Sales\nWest,Café,100\n".encode("utf-8")

    df = load_tabular_file(BytesIO(raw), "csv")

    assert df.shape == (1, 3)
    assert list(df.columns) == ["Region", "Product", "Sales"]
    assert df["Product"].iloc[0] == "Café"


def test_csv_cp1252():
    raw = "Region,Product,Sales\nWest,Café,100\n".encode("cp1252")

    df = load_tabular_file(BytesIO(raw), "csv")

    assert df.shape == (1, 3)
    assert df["Product"].iloc[0] == "Café"


def test_csv_semicolon():
    raw = "Region;Product;Sales\nWest;Office;100\n".encode("utf-8")

    df = load_tabular_file(BytesIO(raw), "csv")

    assert df.shape == (1, 3)


def test_csv_tab():
    raw = "Region\tProduct\tSales\nWest\tOffice\t100\n".encode("utf-8")

    df = load_tabular_file(BytesIO(raw), "tsv")

    assert df.shape == (1, 3)


def test_csv_pipe():
    raw = "Region|Product|Sales\nWest|Office|100\n".encode("utf-8")

    df = load_tabular_file(BytesIO(raw), "csv")

    assert df.shape == (1, 3)


def test_json_records():
    raw = b'[{"Region":"West","Sales":100},{"Region":"East","Sales":200}]'

    df = load_tabular_file(BytesIO(raw), "json")

    assert df.shape == (2, 2)
    assert list(df.columns) == ["Region", "Sales"]


def test_jsonl_records():
    raw = (
        b'{"Region":"West","Sales":100}\n'
        b'{"Region":"East","Sales":200}\n'
    )

    df = load_tabular_file(BytesIO(raw), "jsonl")

    assert df.shape == (2, 2)


def test_excel_xlsx():
    buffer = BytesIO()

    source = pd.DataFrame({
        "Region": ["West", "East"],
        "Sales": [100, 200],
    })

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        source.to_excel(writer, index=False)

    buffer.seek(0)

    df = load_tabular_file(buffer, "excel")

    assert df.shape == (2, 2)
    assert list(df.columns) == ["Region", "Sales"]
