"""Run deterministic pre-deployment verification for DataLens AI."""
from __future__ import annotations

from pathlib import Path
import ast
import subprocess
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run(command: list[str], label: str) -> None:
    print(f"[{label}] {' '.join(command)}")
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def _static_page_audit() -> None:
    pages = sorted((ROOT / "app" / "pages").glob("*.py"))
    if not pages:
        raise RuntimeError("No Streamlit pages were found.")
    for page in pages:
        ast.parse(page.read_text(encoding="utf-8"), filename=str(page))
    print(f"PASS: parsed {len(pages)} Streamlit pages")


def main() -> int:
    print("DataLens AI production audit")
    print("=" * 36)

    print("[1/9] Python compilation + Streamlit page syntax")
    _run([sys.executable, "-m", "compileall", "-q", "app", "src", "tests", "scripts"], "compile")
    _static_page_audit()

    print("[2/9] Automated test suite")
    _run([sys.executable, "-m", "pytest", "-q"], "pytest")

    print("[3/9] Streamlit headless page runtime")
    _run([sys.executable, "scripts/streamlit_runtime_audit.py"], "streamlit-runtime")

    print("[4/9] Core end-to-end workflow")
    _run([sys.executable, "scripts/runtime_flow_audit.py"], "runtime-flow")

    print("[5/9] Smoke test")
    _run([sys.executable, "scripts/smoke_test.py"], "smoke")

    print("[6/9] Dependency health")
    from src.health.healthcheck import health_report
    health = health_report()
    if health["failed_dependencies"]:
        print("FAIL: missing/broken dependencies:", ", ".join(health["failed_dependencies"]))
        return 2
    print(f"PASS: Python {health['python']}; all runtime dependencies import successfully")

    print("[7/9] Statistics + A/B deterministic checks")
    from src.statistics.ab_testing import two_proportion_ab_test
    from src.statistics.hypothesis import one_sample_ttest, independent_ttest, chi_square_test
    import numpy as np

    one = one_sample_ttest(pd.Series([1, 2, 3, 4, 5]), 0)
    assert abs(one["statistic"] - 4.242640687) < 1e-6
    two = independent_ttest(pd.Series([1, 2, 3, 4]), pd.Series([5, 6, 7, 8]))
    assert two["p_value"] < 0.05
    chi = chi_square_test(pd.DataFrame([[20, 5], [5, 20]]))
    assert chi["p_value"] < 0.05
    ab = two_proportion_ab_test(50, 1000, 70, 1000)
    assert ab["confidence_interval_lower"] < ab["absolute_uplift"] < ab["confidence_interval_upper"]
    print("PASS: hypothesis, association and A/B calculations")

    print("[8/9] Representative ML + export/reload workflow")
    from src.ml.classification import train_classification_models
    from src.ml.regression import train_regression_models
    from src.ml.model_selection import choose_best_classification, choose_best_regression
    from src.ml.export import export_model_bundle, validate_model_bundle

    sample = pd.read_csv(ROOT / "sample_data" / "datalens_retail_business_sample.csv")

    classification_valid = sample["customer_segment"].notna()
    Xc = sample.loc[classification_valid].drop(columns=["customer_segment"])
    yc = sample.loc[classification_valid, "customer_segment"]
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42, stratify=yc
    )
    classification = train_classification_models(Xc_train, Xc_test, yc_train, yc_test)
    best_c = choose_best_classification(classification)
    bundle = export_model_bundle(
        best_c.pipeline,
        best_c.model_name,
        "Classification",
        {**best_c.holdout_metrics, **best_c.cv_metrics},
        list(Xc.columns),
        target_classes=best_c.target_classes,
    )
    loaded = validate_model_bundle(bundle)
    predictions = loaded["model"].predict(Xc_test)
    assert len(predictions) == len(Xc_test)
    assert set(predictions).issubset(set(yc.unique()))
    print(f"PASS: classification suite ({len(classification)} models), best={best_c.model_name}")

    Xr = sample.drop(columns=["revenue"])
    yr = pd.to_numeric(sample["revenue"], errors="coerce")
    valid = yr.notna()
    Xr, yr = Xr.loc[valid], yr.loc[valid]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)
    regression = train_regression_models(Xr_train, Xr_test, yr_train, yr_test)
    best_r = choose_best_regression(regression)
    assert np.isfinite(best_r.holdout_metrics["mae"])
    print(f"PASS: regression suite ({len(regression)} models), best={best_r.model_name}")

    print("[9/9] Deployment package integrity")
    required = [
        ROOT / "app/streamlit_app.py",
        ROOT / "app/pages/04_statistics.py",
        ROOT / "app/pages/06_machine_learning.py",
        ROOT / "app/pages/07_ai_analyst.py",
        ROOT / "src/ml/export.py",
        ROOT / "src/statistics/ab_testing.py",
        ROOT / "src/statistics/hypothesis.py",
        ROOT / "PRODUCTION_CHECKLIST.md",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        print("FAIL: missing production files:", ", ".join(missing))
        return 3
    print("PASS: production files present")

    print("=" * 36)
    print("PRODUCTION AUDIT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
