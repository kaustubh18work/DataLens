"""End-to-end deterministic DataLens workflow audit without a browser.

This is intentionally independent of Streamlit so it can validate the core
business workflow in CI/container environments where a browser is unavailable.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from src.analytics.kpis import calculate_kpis
    from src.analytics.trends import time_series_summary, try_parse_datetime_columns
    from src.ai.agent import run_analyst
    from src.cleaning.cleaning_pipeline import clean_basic
    from src.exports import build_excel_workbook, build_powerbi_package
    from src.ingestion.loaders import load_tabular_file
    from src.ml.dataset_profiler import profile_for_ml
    from src.ml.export import export_model_bundle, validate_model_bundle
    from src.ml.classification import train_classification_models
    from src.ml.model_selection import choose_best_classification
    from src.profiling.profiler import profile_dataframe
    from src.quality.quality_score import calculate_quality_score
    from src.reports.professional_report import build_report_markdown
    from src.statistics.ab_testing import two_proportion_ab_test
    from src.statistics.hypothesis import chi_square_test, independent_ttest, one_sample_ttest

    source = ROOT / "sample_data" / "datalens_retail_business_sample.csv"
    raw_bytes = source.read_bytes()
    loaded = load_tabular_file(BytesIO(raw_bytes), "csv")
    assert not loaded.empty
    cleaned, _ = clean_basic(loaded)
    assert not cleaned.empty

    profile = profile_dataframe(cleaned)
    quality = calculate_quality_score(cleaned)
    kpis = calculate_kpis(cleaned)
    assert profile["rows"] == len(cleaned)
    assert 0 <= quality["score"] <= 100
    assert isinstance(kpis, pd.DataFrame)

    parsed = try_parse_datetime_columns(cleaned)
    dates = [c for c in parsed.columns if pd.api.types.is_datetime64_any_dtype(parsed[c])]
    numeric = list(parsed.select_dtypes(include="number").columns)
    assert dates and numeric
    trend = time_series_summary(parsed, dates[0], numeric[0])
    assert not trend.empty

    stats_one = one_sample_ttest(parsed[numeric[0]], float(parsed[numeric[0]].mean()))
    assert "statistic" in stats_one and "p_value" in stats_one
    if len(numeric) >= 2:
        stats_two = independent_ttest(parsed[numeric[0]], parsed[numeric[1]])
        assert 0 <= stats_two["p_value"] <= 1
    chi = chi_square_test(pd.crosstab(parsed["region"], parsed["payment_method"]))
    assert 0 <= chi["p_value"] <= 1
    ab = two_proportion_ab_test(50, 1000, 70, 1000)
    assert 0 <= ab["p_value"] <= 1

    ml_profile = profile_for_ml(parsed)
    assert ml_profile.counts.get("unknown", 0) >= 0
    target = "customer_segment"
    y = parsed[target].dropna()
    X = parsed.loc[y.index].drop(columns=[target])
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = train_classification_models(X_train, X_test, y_train, y_test)
    best = choose_best_classification(models)
    assert len(models) == 4
    assert 0 <= best.holdout_metrics["accuracy"] <= 1
    bundle = export_model_bundle(best.pipeline, best.model_name, "Classification", best.holdout_metrics, list(X.columns), best.target_classes)
    loaded_bundle = validate_model_bundle(bundle)
    predictions = loaded_bundle["model"].predict(X_test)
    assert len(predictions) == len(X_test)

    report = build_report_markdown("sample.csv", profile, quality, [], kpis)
    assert "DataLens AI" in report
    assert build_excel_workbook(parsed, "sample.csv")
    assert build_powerbi_package(parsed, "sample.csv")

    analyst = run_analyst("Which region has the highest revenue?", parsed, use_llm=False)
    assert analyst.answer
    assert analyst.visualization is not None

    print("PASS: end-to-end ingestion → cleaning → analytics → statistics → ML → export → report → AI analyst")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
