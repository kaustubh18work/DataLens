from __future__ import annotations
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def exponential_smoothing_forecast(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    periods: int = 6,
    seasonal_periods: int | None = None,
) -> dict:
    """Forecast a monthly business metric for a user-selected horizon.

    ``periods`` is the number of future months. Long horizons are supported,
    but the returned metadata explicitly communicates that uncertainty grows
    with forecast distance and that multi-year forecasts are strategic
    outlooks rather than precise commitments.
    """
    if periods < 1:
        raise ValueError("Forecast horizon must contain at least one future month.")
    if periods > 120:
        raise ValueError("Forecast horizon cannot exceed 120 months (10 years).")

    work = df[[date_column, metric]].copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce", format="mixed")
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna().sort_values(date_column)

    series = work.set_index(date_column)[metric].resample("ME").sum().dropna()
    if len(series) < 6:
        raise ValueError("At least six monthly observations are required.")

    # Annual seasonality is only defensible when enough history exists to
    # observe it more than once. Otherwise use a trend-only model.
    selected_seasonal_periods = seasonal_periods
    if selected_seasonal_periods is None and len(series) >= 24:
        selected_seasonal_periods = 12
    seasonal = (
        "add"
        if selected_seasonal_periods and len(series) >= selected_seasonal_periods * 2
        else None
    )

    model = ExponentialSmoothing(
        series,
        trend="add",
        seasonal=seasonal,
        seasonal_periods=selected_seasonal_periods if seasonal else None,
        initialization_method="estimated",
    ).fit(optimized=True)

    forecast = model.forecast(periods)

    # Approximate prediction bands from historical residual volatility. These
    # are intentionally labelled as uncertainty bands, not formal guarantees.
    fitted = pd.Series(model.fittedvalues, index=series.index)
    residual_std = float((series - fitted).std(ddof=1)) if len(series) > 2 else 0.0
    step = pd.Series(range(1, periods + 1), index=forecast.index, dtype=float)
    uncertainty = 1.96 * residual_std * step.pow(0.5)
    lower = forecast - uncertainty
    upper = forecast + uncertainty

    forecast_frame = forecast.rename(metric).to_frame()
    forecast_frame["lower"] = lower
    forecast_frame["upper"] = upper
    forecast_frame["horizon_month"] = range(1, periods + 1)

    first_value = float(series.iloc[-1])
    end_value = float(forecast.iloc[-1])
    projected_change_pct = (
        ((end_value - first_value) / abs(first_value) * 100) if first_value else None
    )

    horizon_years = periods / 12
    confidence_level = "high" if periods <= 6 else "moderate" if periods <= 24 else "lower"
    annual = forecast_frame[metric].groupby(forecast_frame.index.year).sum().reset_index()
    annual.columns = ["year", metric]

    return {
        "historical": series.reset_index(name=metric),
        "forecast": forecast_frame.reset_index(),
        "model": "Exponential Smoothing",
        "frequency": "monthly",
        "periods": periods,
        "horizon_months": periods,
        "horizon_years": round(horizon_years, 2),
        "horizon_label": (
            f"{periods} months" if periods < 12 else
            f"{periods // 12} year{'s' if periods // 12 != 1 else ''}" +
            (f" {periods % 12} months" if periods % 12 else "")
        ),
        "historical_periods": len(series),
        "seasonality_used": bool(seasonal),
        "seasonal_periods": selected_seasonal_periods if seasonal else None,
        "residual_std": residual_std,
        "projected_change_pct": projected_change_pct,
        "confidence_level": confidence_level,
        "uncertainty_note": (
            "Forecast uncertainty increases with horizon. Multi-year results should be used as a strategic outlook and reforecast as new actuals arrive."
            if periods > 24
            else "Forecast uncertainty increases with horizon; compare forecast with actuals and reforecast as new data arrives."
        ),
        "annual_summary": annual.to_dict(orient="records"),
    }
