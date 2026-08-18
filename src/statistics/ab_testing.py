from __future__ import annotations

from scipy import stats


def _wilson_interval(successes: int, trials: int, z: float) -> tuple[float, float]:
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * ((p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5) / denom
    return max(0.0, center - half), min(1.0, center + half)


def two_proportion_ab_test(
    control_successes: int,
    control_trials: int,
    treatment_successes: int,
    treatment_trials: int,
    confidence: float = 0.95,
    alpha: float = 0.05,
) -> dict:
    if min(control_trials, treatment_trials) <= 0:
        raise ValueError("Trial counts must be positive.")
    if not (0 <= control_successes <= control_trials):
        raise ValueError("Invalid control successes.")
    if not (0 <= treatment_successes <= treatment_trials):
        raise ValueError("Invalid treatment successes.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    p_control = control_successes / control_trials
    p_treatment = treatment_successes / treatment_trials
    absolute_uplift = p_treatment - p_control
    relative_uplift = absolute_uplift / p_control if p_control != 0 else None

    # Use the standard two-proportion z-test when the normal approximation is
    # appropriate. For sparse 2x2 tables, Fisher's exact test is safer.
    failures_control = control_trials - control_successes
    failures_treatment = treatment_trials - treatment_successes
    pooled = (control_successes + treatment_successes) / (control_trials + treatment_trials)
    pooled_variance = pooled * (1 - pooled) * (1 / control_trials + 1 / treatment_trials)
    pooled_se = pooled_variance ** 0.5
    expected = [
        control_trials * pooled,
        control_trials * (1 - pooled),
        treatment_trials * pooled,
        treatment_trials * (1 - pooled),
    ]
    sparse = any(value < 5 for value in expected)
    if sparse:
        odds_ratio, p_value = stats.fisher_exact(
            [[control_successes, failures_control], [treatment_successes, failures_treatment]],
            alternative="two-sided",
        )
        z_statistic = 0.0 if pooled_se == 0 else absolute_uplift / pooled_se
        test_method = "Fisher's exact test"
        odds_ratio = float(odds_ratio)
    else:
        z_statistic = (absolute_uplift / pooled_se) if pooled_se else 0.0
        p_value = 2 * stats.norm.sf(abs(z_statistic)) if pooled_se else (1.0 if absolute_uplift == 0 else 0.0)
        odds_ratio = None
        test_method = "Two-proportion z-test"

    z_critical = stats.norm.ppf((1 + confidence) / 2)
    control_low, control_high = _wilson_interval(control_successes, control_trials, z_critical)
    treatment_low, treatment_high = _wilson_interval(treatment_successes, treatment_trials, z_critical)
    # Newcombe's Wilson-score interval for the difference in two independent proportions.
    ci_lower = absolute_uplift - ((p_control - control_low) ** 2 + (treatment_high - p_treatment) ** 2) ** 0.5
    ci_upper = absolute_uplift + ((control_high - p_control) ** 2 + (p_treatment - treatment_low) ** 2) ** 0.5

    significant = bool(p_value < alpha)
    if significant and absolute_uplift > 0:
        winner = "Treatment"
    elif significant and absolute_uplift < 0:
        winner = "Control"
    else:
        winner = "No clear winner"

    return {
        "control_conversion": float(p_control),
        "treatment_conversion": float(p_treatment),
        "absolute_uplift": float(absolute_uplift),
        "relative_uplift": None if relative_uplift is None else float(relative_uplift),
        "z_statistic": float(z_statistic), "statistic": float(z_statistic),
        "p_value": float(p_value), "alpha": float(alpha), "confidence": float(confidence),
        "confidence_interval_lower": float(ci_lower), "confidence_interval_upper": float(ci_upper),
        "control_rate_ci_lower": float(control_low), "control_rate_ci_upper": float(control_high),
        "treatment_rate_ci_lower": float(treatment_low), "treatment_rate_ci_upper": float(treatment_high),
        "statistically_significant": significant,
        "statistically_significant_at_0_05": bool(p_value < 0.05),
        "winner": winner,
        "test_method": test_method,
        "odds_ratio": odds_ratio,
        "assumption_warning": (
            "Some expected counts are below 5, so Fisher's exact test was used instead of the normal approximation."
            if sparse else None
        ),
        "interpretation": (
            f"{winner} shows a statistically significant difference in conversion rate."
            if significant else
            "The observed conversion difference is not statistically significant at the selected threshold."
        ),
    }
