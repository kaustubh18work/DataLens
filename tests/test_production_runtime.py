import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.analytics.trends import time_series_summary, try_parse_datetime_columns
from src.ml.classification import train_classification_models
from src.ml.dataset_profiler import profile_for_ml
from src.ml.export import export_model_bundle, validate_model_bundle
from src.ml.preprocessing import build_preprocessor
from src.ml.regression import train_regression_models
from src.ml.model_selection import choose_best_classification, choose_best_regression
from src.statistics.ab_testing import two_proportion_ab_test
from src.statistics.hypothesis import chi_square_test, independent_ttest, one_sample_ttest


def test_statistics_return_stable_public_schema():
    result = one_sample_ttest(pd.Series([1, 2, 3, 4, 5]), 0)
    assert "statistic" in result and "p_value" in result and "significant" in result
    assert np.isclose(result["statistic"], 4.242640687)


def test_ab_test_returns_uplift_and_confidence_interval():
    result = two_proportion_ab_test(50, 1000, 70, 1000)
    assert result["treatment_conversion"] == 0.07
    assert result["control_conversion"] == 0.05
    assert result["confidence_interval_lower"] < result["absolute_uplift"] < result["confidence_interval_upper"]
    assert result["winner"] in {"Treatment", "Control", "No clear winner"}


def test_other_statistical_tests_are_numerically_valid():
    t = independent_ttest(pd.Series([1, 2, 3, 4]), pd.Series([5, 6, 7, 8]))
    assert t["p_value"] < 0.05
    table = pd.DataFrame([[20, 5], [5, 20]])
    chi = chi_square_test(table)
    assert chi["statistic"] > 0
    assert chi["p_value"] < 0.05


def test_ml_profiler_deduplicates_task_recommendations():
    df = pd.DataFrame({
        "region": ["West", "East", "North", "South"] * 5,
        "channel": ["A", "B"] * 10,
        "revenue": np.arange(20) + 100,
        "profit": np.arange(20) + 20,
        "sales_channel": [None] * 20,
    })
    profile = profile_for_ml(df)
    task_names = [x["task"] for x in profile.recommended_tasks]
    assert len(task_names) == len(set(task_names))
    assert any(x["task"] == "Classification" for x in profile.recommended_tasks)


def test_empty_feature_columns_are_removed_before_preprocessing():
    df = pd.DataFrame({"revenue": [1, 2, 3], "sales_channel": [None, None, None]})
    preprocessor = build_preprocessor(df)
    transformed = preprocessor.fit_transform(df)
    assert transformed.shape[0] == 3


def test_classification_model_suite_trains_and_exports():
    df = pd.DataFrame({
        "region": ["A", "B", "C"] * 30,
        "revenue": np.arange(90) + 100,
        "profit": np.arange(90) + 20,
        "sales_channel": [None] * 90,
    })
    X = df.drop(columns=["region"])
    y = df["region"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    results = train_classification_models(X_train, X_test, y_train, y_test)
    assert {r.model_name for r in results} == {"Logistic Regression", "Random Forest", "XGBoost", "LightGBM"}
    best = choose_best_classification(results)
    bundle = export_model_bundle(best.pipeline, best.model_name, "Classification", {**best.holdout_metrics, **best.cv_metrics}, list(X.columns))
    loaded = validate_model_bundle(bundle)
    assert loaded["metadata"]["model_name"] == best.model_name
    predictions = loaded["model"].predict(X_test)
    assert len(predictions) == len(X_test)


def test_regression_model_suite_trains():
    df = pd.DataFrame({
        "region": ["A", "B", "C"] * 30,
        "revenue": np.arange(90) * 2.0 + 100,
        "profit": np.arange(90) + 20,
        "sales_channel": [None] * 90,
    })
    X = df.drop(columns=["revenue"])
    y = df["revenue"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    results = train_regression_models(X_train, X_test, y_train, y_test)
    assert {r.model_name for r in results} == {"Ridge Regression", "Random Forest", "XGBoost", "LightGBM"}
    best = choose_best_regression(results)
    assert np.isfinite(best.holdout_metrics["mae"])


def test_trend_parser_and_month_end_are_warning_free():
    df = pd.DataFrame({"date": ["01/01/2026", "02/01/2026", "03/01/2026"], "revenue": [10, 20, 30]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parsed = try_parse_datetime_columns(df)
        summary = time_series_summary(parsed, "date", "revenue", "M")
    assert not [w for w in caught if "Could not infer format" in str(w.message)]
    assert len(summary) == 3


def test_classification_export_restores_original_labels():
    df = pd.DataFrame({
        "segment": ["Gold", "Silver", "Bronze"] * 30,
        "revenue": np.arange(90) + 100,
    })
    X = df[["revenue"]]
    y = df["segment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    results = train_classification_models(X_train, X_test, y_train, y_test)
    best = choose_best_classification(results)
    bundle = export_model_bundle(
        best.pipeline,
        best.model_name,
        "Classification",
        {**best.holdout_metrics, **best.cv_metrics},
        list(X.columns),
        target_classes=best.target_classes,
    )
    loaded = validate_model_bundle(bundle)
    predictions = loaded["model"].predict(X_test)
    assert set(predictions).issubset(set(y.unique()))
    assert all(isinstance(value, str) for value in predictions)
    assert loaded["metadata"]["format"] == "DataLens model bundle v2"


def test_ml_profile_rejects_empty_classification_target():
    df = pd.DataFrame({
        "region": [None] * 20,
        "revenue": np.arange(20) + 1,
    })
    profile = profile_for_ml(df)
    assert all(task.get("target") != "region" for task in profile.recommended_tasks)


def test_target_leakage_guard_identifies_exact_copy():
    from src.ml.leakage import detect_target_leakage
    y = pd.Series([10, 20, 30, 40])
    X = pd.DataFrame({"revenue_copy": y, "safe_feature": [1, 2, 3, 4]})
    findings = detect_target_leakage(X, y, "revenue")
    assert any(item["column"] == "revenue_copy" for item in findings)


def test_nonparametric_and_anova_statistics_have_public_contracts():
    from src.statistics.hypothesis import mann_whitney_test, one_way_anova

    mw = mann_whitney_test(pd.Series([1, 2, 3, 4]), pd.Series([5, 6, 7, 8]))
    assert "statistic" in mw and "p_value" in mw and "significant" in mw
    assert mw["p_value"] < 0.05

    anova = one_way_anova([
        pd.Series([1, 2, 3]),
        pd.Series([5, 6, 7]),
        pd.Series([9, 10, 11]),
    ])
    assert "statistic" in anova and "p_value" in anova and "significant" in anova
    assert anova["p_value"] < 0.05


def test_ab_test_uses_exact_method_for_sparse_counts():
    result = two_proportion_ab_test(1, 10, 4, 10)
    assert result["test_method"] == "Fisher's exact test"
    assert result["assumption_warning"]
    assert 0 <= result["p_value"] <= 1


def test_semantic_typing_does_not_misclassify_text_as_numeric_business_metrics():
    from src.profiling.semantic_types import infer_semantic_types

    df = pd.DataFrame({
        "sales_channel": ["Online", "Store", "Partner"],
        "sales_rep": ["Asha", "Rahul", "Vikram"],
        "customer_segment": ["Consumer", "Corporate", "SMB"],
        "sales": [100.0, 200.0, 150.0],
    })
    semantic = infer_semantic_types(df)
    assert semantic["sales_channel"] == "categorical"
    assert semantic["sales_rep"] == "categorical"
    assert semantic["customer_segment"] == "categorical"
    assert semantic["sales"] == "metric"


def test_ml_profile_does_not_show_boolean_fields_twice_as_binary():
    df = pd.DataFrame({
        "is_active": [True, False, True, False] * 5,
        "region": ["West", "East", "North", "South"] * 5,
        "revenue": np.arange(20) + 100,
    })
    profile = profile_for_ml(df)
    boolean_fields = set(profile.columns_by_type.get("boolean", []))
    binary_fields = set(profile.columns_by_type.get("binary", []))
    assert boolean_fields.isdisjoint(binary_fields)
    assert "is_active" in boolean_fields
