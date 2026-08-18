from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def _decision(p_value: float, alpha: float = 0.05) -> bool:
    return bool(p_value < alpha)


def _validate_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")


def _t_confidence_interval(mean: float, standard_error: float, df: int, confidence: float = 0.95) -> tuple[float, float]:
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    if standard_error == 0:
        return mean, mean
    critical = float(stats.t.ppf((1 + confidence) / 2, df))
    margin = critical * standard_error
    return mean - margin, mean + margin


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    pooled_df = len(a) + len(b) - 2
    if pooled_df <= 0:
        return None
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / pooled_df)
    if pooled == 0:
        return 0.0 if math.isclose(float(np.mean(a)), float(np.mean(b))) else None
    return float((np.mean(a) - np.mean(b)) / pooled)


def one_sample_ttest(series: pd.Series, population_mean: float, alpha: float = 0.05, confidence: float = 0.95) -> dict:
    values = _clean_numeric(series)
    if len(values) < 2:
        raise ValueError("At least two observations are required.")
    _validate_alpha(alpha)
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    mean = float(values.mean())
    std = float(values.std(ddof=1))
    if std == 0:
        if math.isclose(mean, float(population_mean)):
            return {
                "test": "One-sample t-test", "n": len(values),
                "sample_mean": mean, "population_mean": float(population_mean),
                "statistic": 0.0, "t_statistic": 0.0, "p_value": 1.0,
                "alpha": float(alpha), "confidence": float(confidence), "degrees_of_freedom": len(values) - 1,
                "effect_size": 0.0, "confidence_interval_lower": mean, "confidence_interval_upper": mean,
                "significant": False,
                "interpretation": "All observations equal the reference value, so there is no evidence of a difference.",
            }
        raise ValueError("A one-sample t-test is undefined when all observations are identical and differ from the reference value.")

    result = stats.ttest_1samp(values, popmean=population_mean)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    se = std / math.sqrt(len(values))
    low, high = _t_confidence_interval(mean, se, len(values) - 1, confidence)
    effect = float((mean - float(population_mean)) / std)
    return {
        "test": "One-sample t-test", "n": len(values),
        "sample_mean": mean, "population_mean": float(population_mean),
        "statistic": statistic, "t_statistic": statistic, "p_value": p_value,
        "alpha": float(alpha), "confidence": float(confidence), "degrees_of_freedom": len(values) - 1,
        "effect_size": effect, "confidence_interval_lower": float(low), "confidence_interval_upper": float(high),
        "significant": _decision(p_value, alpha),
        "interpretation": (
            "The sample provides statistically significant evidence that the mean differs from the reference value."
            if p_value < alpha else
            "The sample does not provide statistically significant evidence that the mean differs from the reference value."
        ),
    }


def independent_ttest(
    group_a: pd.Series,
    group_b: pd.Series,
    equal_var: bool = False,
    alpha: float = 0.05,
    confidence: float = 0.95,
) -> dict:
    a, b = _clean_numeric(group_a), _clean_numeric(group_b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group requires at least two observations.")
    _validate_alpha(alpha)
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    mean_a, mean_b = float(a.mean()), float(b.mean())
    difference = mean_a - mean_b
    if float(a.std(ddof=1)) == 0 and float(b.std(ddof=1)) == 0:
        if math.isclose(mean_a, mean_b):
            return {
                "test": "Independent two-sample t-test", "n_a": len(a), "n_b": len(b),
                "mean_a": mean_a, "mean_b": mean_b, "difference": 0.0,
                "statistic": 0.0, "t_statistic": 0.0, "p_value": 1.0,
                "alpha": float(alpha), "confidence": float(confidence), "degrees_of_freedom": len(a) + len(b) - 2,
                "effect_size": 0.0, "confidence_interval_lower": 0.0, "confidence_interval_upper": 0.0,
                "significant": False,
                "interpretation": "Both groups are constant at the same value, so there is no evidence of a difference.",
            }
        raise ValueError("The two-sample t-test is undefined when both groups are constant at different values.")

    result = stats.ttest_ind(a, b, equal_var=equal_var)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(va / len(a) + vb / len(b))
    if equal_var:
        degrees = len(a) + len(b) - 2
    else:
        numerator = (va / len(a) + vb / len(b)) ** 2
        denominator = (va * va / (len(a) ** 2 * (len(a) - 1))) + (vb * vb / (len(b) ** 2 * (len(b) - 1)))
        degrees = max(1, int(round(numerator / denominator))) if denominator else len(a) + len(b) - 2
    low, high = _t_confidence_interval(difference, se, degrees, confidence)
    effect = _cohens_d(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
    return {
        "test": "Independent two-sample t-test", "n_a": len(a), "n_b": len(b),
        "mean_a": mean_a, "mean_b": mean_b, "difference": difference,
        "statistic": statistic, "t_statistic": statistic, "p_value": p_value,
        "alpha": float(alpha), "confidence": float(confidence), "degrees_of_freedom": int(degrees),
        "effect_size": effect, "confidence_interval_lower": float(low), "confidence_interval_upper": float(high),
        "significant": _decision(p_value, alpha), "equal_variance_assumed": bool(equal_var),
        "interpretation": (
            "The group means differ significantly at the selected threshold."
            if p_value < alpha else
            "There is insufficient statistical evidence that the group means differ."
        ),
    }


def mann_whitney_test(group_a: pd.Series, group_b: pd.Series, alpha: float = 0.05) -> dict:
    """Non-parametric two-group comparison for ordinal/non-normal numeric data."""
    a, b = _clean_numeric(group_a), _clean_numeric(group_b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group requires at least two observations.")
    _validate_alpha(alpha)
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    p_value = float(result.pvalue)
    statistic = float(result.statistic)
    return {
        "test": "Mann-Whitney U test", "n_a": len(a), "n_b": len(b),
        "median_a": float(a.median()), "median_b": float(b.median()),
        "difference": float(a.median() - b.median()), "statistic": statistic,
        "u_statistic": statistic, "p_value": p_value, "alpha": float(alpha),
        "significant": _decision(p_value, alpha),
        "interpretation": (
            "The two groups show a statistically significant difference in their distributions."
            if p_value < alpha else
            "There is insufficient statistical evidence that the two groups differ in their distributions."
        ),
    }


def one_way_anova(groups: list[pd.Series], alpha: float = 0.05) -> dict:
    """Compare the means of three or more independent groups."""
    cleaned = [_clean_numeric(group) for group in groups]
    if len(cleaned) < 3:
        raise ValueError("ANOVA requires at least three groups.")
    if any(len(group) < 2 for group in cleaned):
        raise ValueError("Each ANOVA group requires at least two observations.")
    _validate_alpha(alpha)
    result = stats.f_oneway(*cleaned)
    p_value = float(result.pvalue)
    statistic = float(result.statistic)
    return {
        "test": "One-way ANOVA", "groups": len(cleaned),
        "sample_sizes": [len(group) for group in cleaned],
        "statistic": statistic, "f_statistic": statistic, "p_value": p_value,
        "alpha": float(alpha), "significant": _decision(p_value, alpha),
        "interpretation": (
            "At least one group mean differs significantly from the others. A post-hoc comparison is recommended to identify which groups differ."
            if p_value < alpha else
            "There is insufficient statistical evidence that the group means differ."
        ),
    }


def chi_square_test(table: pd.DataFrame, alpha: float = 0.05) -> dict:
    if table.empty or table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError("A chi-square test requires at least a 2×2 contingency table.")
    if (table < 0).any().any():
        raise ValueError("Contingency tables cannot contain negative counts.")
    if table.to_numpy().sum() <= 0:
        raise ValueError("Contingency table must contain at least one observation.")
    _validate_alpha(alpha)
    result = stats.chi2_contingency(table)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    n = float(table.to_numpy().sum())
    r, k = table.shape
    cramers_v = (statistic / (n * min(k - 1, r - 1))) ** 0.5 if n else 0.0
    expected_warning = bool((result.expected_freq < 5).any())
    return {
        "test": "Chi-square independence test", "statistic": statistic, "chi2": statistic,
        "p_value": p_value, "degrees_of_freedom": int(result.dof), "alpha": float(alpha),
        "significant": _decision(p_value, alpha), "expected": result.expected_freq.tolist(),
        "cramers_v": float(cramers_v), "sample_size": int(n),
        "assumption_warning": "Some expected cell counts are below 5; interpret the chi-square approximation cautiously." if expected_warning else None,
        "interpretation": (
            "There is statistically significant evidence of an association between the categorical variables."
            if p_value < alpha else
            "There is insufficient statistical evidence of an association between the categorical variables."
        ),
    }
