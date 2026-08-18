from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _finish(fig, title: str):
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        font={"family": "Inter, Arial, sans-serif"},
        hovermode="x unified",
    )
    return fig


def line_chart(df, x, y, title=None):
    return _finish(px.line(df, x=x, y=y, markers=True), title or f"{y} over time")


def bar_chart(df, x, y, title=None, horizontal: bool = False):
    if horizontal:
        fig = px.bar(df, x=y, y=x, orientation="h", text_auto=".2s")
    else:
        fig = px.bar(df, x=x, y=y, text_auto=".2s")
    return _finish(fig, title or f"{y} by {x}")


def scatter_chart(df, x, y, title=None):
    return _finish(
        px.scatter(df, x=x, y=y, trendline="ols", opacity=.75),
        title or f"{y} vs {x}",
    )


def histogram(df, x, title=None):
    return _finish(px.histogram(df, x=x, marginal="box"), title or f"Distribution of {x}")


def correlation_heatmap(corr: pd.DataFrame):
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        text=corr.round(2).values,
        texttemplate="%{text}",
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        colorbar={"title": "Correlation"},
    ))
    return _finish(fig, "Correlation between business measures")


def forecast_chart(historical: pd.DataFrame, forecast: pd.DataFrame, date_column: str, metric: str):
    h = historical.copy()
    f = forecast.copy()
    h["series"] = "Actual"
    f["series"] = "Forecast"
    h = h.rename(columns={metric: "value", date_column: "date"})
    f = f.rename(columns={metric: "value", "index": "date", date_column: "date"})
    combined = pd.concat([h[["date", "value", "series"]], f[["date", "value", "series"]]], ignore_index=True)
    return _finish(
        px.line(combined, x="date", y="value", color="series", markers=True),
        f"{metric.replace('_', ' ').title()} — actuals and forecast",
    )
