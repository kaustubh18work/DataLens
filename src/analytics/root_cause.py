from __future__ import annotations

import pandas as pd


def rank_group_drivers(
    df: pd.DataFrame,
    dimension: str,
    metric: str,
    top_n: int = 10,
) -> pd.DataFrame:
    work = df[[dimension, metric]].copy()
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna(subset=[metric])

    grouped = (
        work.groupby(dimension, dropna=False)[metric]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
    grouped["share_pct"] = (
        grouped["sum"] / grouped["sum"].sum() * 100
        if grouped["sum"].sum() != 0
        else 0
    )
    return grouped.sort_values("sum", ascending=False).head(top_n)


def compare_periods(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    periods: tuple[str, str],
) -> pd.DataFrame:
    work = df[[date_column, metric]].copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce", format="mixed")
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna()

    work["period"] = work[date_column].dt.to_period("M").astype(str)
    selected = work[work["period"].isin(periods)]

    result = (
        selected.groupby("period")[metric]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )

    if len(result) == 2:
        base = result.iloc[0]["sum"]
        result["change_pct_vs_first"] = (
            (result["sum"] - base) / abs(base) * 100
            if base != 0 else None
        )
    return result
