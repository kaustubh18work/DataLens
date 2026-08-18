from __future__ import annotations

from io import BytesIO
from pathlib import Path
import json
import zipfile

import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from src.analytics.kpis import calculate_kpis
from src.profiling.profiler import profile_dataframe
from src.profiling.semantic_types import infer_semantic_types
from src.quality.quality_score import calculate_quality_score


def _format_workbook_sheet(worksheet) -> None:
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    header_fill = PatternFill(fill_type="solid", fgColor="2563EB")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center")
    for column_cells in worksheet.columns:
        values = [str(cell.value) if cell.value is not None else "" for cell in column_cells]
        width = min(max(max((len(value) for value in values), default=10) + 2, 10), 42)
        worksheet.column_dimensions[get_column_letter(column_cells[0].column)].width = width
    worksheet.row_dimensions[1].height = 22


def build_excel_workbook(df: pd.DataFrame, dataset_name: str) -> bytes:
    profile = profile_dataframe(df)
    quality = calculate_quality_score(df)
    kpis = calculate_kpis(df)
    semantic = infer_semantic_types(df)

    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data", index=False)
        kpis.to_excel(writer, sheet_name="KPI Summary", index=False)
        profile["column_profile"].to_excel(writer, sheet_name="Data Dictionary", index=False)
        pd.DataFrame([{
            "dataset": dataset_name,
            "rows": profile["rows"],
            "columns": profile["columns"],
            "missing_cells": profile["missing_cells"],
            "duplicate_rows": profile["duplicate_rows"],
            "quality_score": quality["score"],
        }]).to_excel(writer, sheet_name="Quality", index=False)
        pd.DataFrame(
            [{"column": column, "semantic_type": semantic_type} for column, semantic_type in semantic.items()]
        ).to_excel(writer, sheet_name="Semantic Types", index=False)
        pd.DataFrame([{
            "Dataset": dataset_name,
            "Purpose": "DataLens AI analytical export",
            "Rows": profile["rows"],
            "Columns": profile["columns"],
            "Quality score": round(float(quality["score"]), 2),
            "Missing cells": profile["missing_cells"],
            "Duplicate rows": profile["duplicate_rows"],
            "Recommended use": "Business review, dashboarding and Power BI semantic-model preparation",
        }]).to_excel(writer, sheet_name="Read Me", index=False)

        for worksheet in writer.book.worksheets:
            _format_workbook_sheet(worksheet)
    return out.getvalue()


def build_powerbi_package(df: pd.DataFrame, dataset_name: str) -> bytes:
    """Create a clean Power BI-ready ZIP containing data and governed metadata."""
    profile = profile_dataframe(df)
    quality = calculate_quality_score(df)
    kpis = calculate_kpis(df)
    semantic = infer_semantic_types(df)

    out = BytesIO()
    safe_stem = Path(dataset_name).stem or "datalens_dataset"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{safe_stem}/data/analytical_dataset.csv", df.to_csv(index=False))
        z.writestr(f"{safe_stem}/documentation/data_dictionary.csv", profile["column_profile"].to_csv(index=False))
        z.writestr(f"{safe_stem}/documentation/semantic_types.csv", pd.DataFrame(
            [{"column": c, "semantic_type": t} for c, t in semantic.items()]
        ).to_csv(index=False))
        z.writestr(f"{safe_stem}/documentation/kpi_summary.csv", kpis.to_csv(index=False))
        z.writestr(f"{safe_stem}/documentation/quality.json", json.dumps({
            "dataset": dataset_name,
            "rows": profile["rows"],
            "columns": profile["columns"],
            "missing_cells": profile["missing_cells"],
            "duplicate_rows": profile["duplicate_rows"],
            "quality_score": quality["score"],
        }, indent=2))
        z.writestr(f"{safe_stem}/documentation/powerbi_notes.md", (
            "# Power BI notes\n\n"
            "1. Import `data/analytical_dataset.csv`.\n"
            "2. Review `documentation/data_dictionary.csv` and `semantic_types.csv`.\n"
            "3. Use `kpi_summary.csv` as the starting point for business measures.\n"
            "4. Review `quality.json` before publishing the semantic model.\n"
            "5. Keep the original DataLens dataset as the source-of-record for lineage.\n"
        ))
        z.writestr(f"{safe_stem}/README.md", (
            "# DataLens AI Power BI-ready package\n\n"
            "Import `data/analytical_dataset.csv` into Power BI. The documentation folder contains "
            "field definitions, semantic types, KPI context and data-quality checks."
        ))
    return out.getvalue()
