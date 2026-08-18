"""Headless Streamlit page smoke test using Streamlit's AppTest framework.

This verifies that every page can execute against the bundled sample dataset
without a browser or a running server. It intentionally does not replace
interactive acceptance testing of buttons/downloads.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:  # noqa: BLE001 - audit must report AppTest import failures
        print(f"FAIL: Streamlit AppTest unavailable: {exc}")
        return 2

    sample = pd.read_csv(ROOT / "sample_data" / "datalens_retail_business_sample.csv")
    pages = sorted((ROOT / "app" / "pages").glob("*.py"))
    failures: list[str] = []

    for page in pages:
        if page.name == "01_upload.py":
            # Upload page needs a real UploadedFile object; static compilation
            # and the dedicated ingestion tests cover its non-UI code paths.
            continue
        try:
            at = AppTest.from_file(str(page), default_timeout=20)
            at.session_state["datalens_cleaned_df"] = sample.copy()
            at.session_state["datalens_raw_df"] = sample.copy()
            at.session_state["datalens_dataset_name"] = "datalens_retail_business_sample.csv"
            at.session_state["datalens_file_type"] = "csv"
            at.run()
            if at.exception:
                failures.append(f"{page.name}: {at.exception[0].value}")
            else:
                print(f"PASS: {page.name}")
        except Exception as exc:  # noqa: BLE001 - continue auditing remaining pages
            failures.append(f"{page.name}: {exc}")

    if failures:
        print("\nFAILURES")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"PASS: {len(pages) - 1} Streamlit pages executed headlessly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
