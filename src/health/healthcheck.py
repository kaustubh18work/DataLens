from __future__ import annotations

from pathlib import Path
import importlib
import sys


REQUIRED_PACKAGES = {
    "pandas": "pandas", "numpy": "numpy", "scipy": "scipy", "scikit-learn": "sklearn",
    "duckdb": "duckdb", "plotly": "plotly", "streamlit": "streamlit", "mlflow": "mlflow",
    "openpyxl": "openpyxl", "PyMuPDF": "pymupdf", "pdfplumber": "pdfplumber",
    "xgboost": "xgboost", "lightgbm": "lightgbm", "shap": "shap", "statsmodels": "statsmodels",
    "openai": "openai", "pydantic": "pydantic", "polars": "polars", "pyarrow": "pyarrow",
}


def check_dependencies() -> dict:
    result = {}
    for package, module_name in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(module_name)
            result[package] = {"status": "ok", "module": module_name, "version": getattr(module, "__version__", "installed")}
        except Exception as exc:  # noqa: BLE001 - health checks must report all import failures
            result[package] = {"status": "error", "error": str(exc)}
    return result


def health_report() -> dict:
    dependencies = check_dependencies()
    failures = [name for name, value in dependencies.items() if value["status"] != "ok"]
    return {
        "status": "error" if failures else "ok",
        "python": sys.version.split()[0],
        "working_directory": str(Path.cwd()),
        "dependencies": dependencies,
        "failed_dependencies": failures,
    }
