from io import BytesIO
import json
import zipfile

import pandas as pd

from src.exports import build_excel_workbook, build_powerbi_package
from src.analytics.kpis import calculate_kpis
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score
from src.reports.professional_report import build_report_markdown


def test_excel_export_contains_reconciled_business_outputs():
    df = pd.DataFrame({"revenue": [100, 200, 300], "orders": [10, 20, 30]})
    workbook = build_excel_workbook(df, "sales.csv")
    xls = pd.ExcelFile(BytesIO(workbook))
    assert set(xls.sheet_names) >= {"Data", "KPI Summary", "Data Dictionary", "Quality"}
    exported_kpis = pd.read_excel(BytesIO(workbook), sheet_name="KPI Summary")
    source_kpis = calculate_kpis(df)
    assert exported_kpis["total"].tolist() == source_kpis["total"].tolist()


def test_powerbi_package_contains_reconciled_data_and_metadata():
    df = pd.DataFrame({"revenue": [100, 200, 300], "orders": [10, 20, 30]})
    package = build_powerbi_package(df, "sales.csv")
    with zipfile.ZipFile(BytesIO(package)) as z:
        names = set(z.namelist())
        assert any(name.endswith("/data/analytical_dataset.csv") for name in names)
        quality_files = [name for name in names if name.endswith("/documentation/quality.json")]
        assert len(quality_files) == 1
        exported = pd.read_csv(BytesIO(z.read(next(name for name in names if name.endswith("/data/analytical_dataset.csv")))))
        assert exported.equals(df)
        quality = json.loads(z.read(quality_files[0]))
        profile = profile_dataframe(df)
        score = calculate_quality_score(df)["score"]
        assert quality["rows"] == profile["rows"]
        assert quality["columns"] == profile["columns"]
        assert quality["quality_score"] == score


def test_report_uses_deterministic_source_metrics():
    df = pd.DataFrame({"revenue": [100, 200, 300]})
    profile = profile_dataframe(df)
    quality = calculate_quality_score(df)
    kpis = calculate_kpis(df)
    report = build_report_markdown("sales.csv", profile, quality, [], kpis)
    assert "**Rows:** 3" in report
    assert "**Columns:** 1" in report
    assert "**Overall score:**" in report
    assert "300" in report or "600" in report


def test_excel_and_powerbi_exports_contain_professional_metadata():
    from io import BytesIO
    from zipfile import ZipFile
    from openpyxl import load_workbook
    from src.exports import build_excel_workbook, build_powerbi_package

    df = pd.DataFrame({"region": ["West", "East", "West"], "revenue": [100, 200, 150]})
    workbook = load_workbook(BytesIO(build_excel_workbook(df, "sample.csv")))
    assert {"Data", "KPI Summary", "Data Dictionary", "Quality", "Semantic Types", "Read Me"}.issubset(workbook.sheetnames)
    assert workbook["Data"].freeze_panes == "A2"

    package = build_powerbi_package(df, "sample.csv")
    with ZipFile(BytesIO(package)) as archive:
        names = set(archive.namelist())
    assert any(name.endswith("semantic_types.csv") for name in names)
    assert any(name.endswith("powerbi_notes.md") for name in names)
