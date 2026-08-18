from __future__ import annotations

import numpy as np
import pandas as pd


def trend_summary(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    freq: str = "M",
) -> dict:
    work = df[[date_column, metric]].copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce", format="mixed")
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna()

    if len(work) < 3:
        raise ValueError("At least three valid time observations are required.")

    indexed = work.set_index(date_column)[metric]
    selected_freq = "ME" if freq == "M" else freq
    series = indexed.resample(selected_freq).sum().dropna()

    # Adapt aggregation for short datasets so a normal daily/weekly dataset
    # does not fail merely because a monthly view has fewer than three points.
    if len(series) < 3 and freq in {"M", "ME"}:
        selected_freq = "W"
        series = indexed.resample(selected_freq).sum().dropna()
    if len(series) < 3:
        selected_freq = "D"
        series = indexed.resample(selected_freq).sum().dropna()
    if len(series) < 3:
        raise ValueError("At least three valid time periods are required for trend analysis.")

    x = np.arange(len(series), dtype=float)
    slope = float(np.polyfit(x, series.values, 1)[0])
    first = float(series.iloc[0])
    last = float(series.iloc[-1])
    pct_change = ((last - first) / abs(first) * 100) if first != 0 else None

    if slope > 0:
        direction = "increasing"
    elif slope < 0:
        direction = "decreasing"
    else:
        direction = "stable"

    return {
        "direction": direction,
        "slope_per_period": slope,
        "first_period_value": first,
        "last_period_value": last,
        "overall_change_pct": pct_change,
        "frequency": selected_freq,
        "periods": len(series),
        "series": series.reset_index(name=metric),
    }
