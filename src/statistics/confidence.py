from __future__ import annotations

import pandas as pd
from scipy import stats


def mean_confidence_interval(
    series: pd.Series,
    confidence: float = 0.95,
) -> dict:
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) < 2:
        raise ValueError("At least two observations are required.")
    mean = values.mean()
    sem = stats.sem(values)
    margin = sem * stats.t.ppf((1 + confidence) / 2, len(values) - 1)
    return {
        "mean": float(mean),
        "confidence": float(confidence),
        "lower": float(mean - margin),
        "upper": float(mean + margin),
        "margin_of_error": float(margin),
        "n": int(len(values)),
    }


def proportion_confidence_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> dict:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("Invalid successes/trials.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    p = successes / trials
    z = stats.norm.ppf((1 + confidence) / 2)
    se = (p * (1 - p) / trials) ** 0.5
    return {
        "proportion": float(p),
        "confidence": float(confidence),
        "lower": float(max(0.0, p - z * se)),
        "upper": float(min(1.0, p + z * se)),
        "n": int(trials),
    }
