import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Visual Analytics",
    "Explore business performance with charts selected around the structure of your dataset.",
    "📈",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.visualization.charts import (
    line_chart, bar_chart, scatter_chart, histogram, correlation_heatmap
)
from src.analytics.correlation import correlation_matrix
from src.analytics.trends import try_parse_datetime_columns, time_series_summary

df = try_parse_datetime_columns(df)
numeric = list(df.select_dtypes(include="number").columns)
categorical = list(df.select_dtypes(include=["object", "string", "category"]).columns)
dates = list(df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns)

chart_type = st.segmented_control(
    "Visualization",
    ["Histogram", "Bar comparison", "Scatter relationship", "Time trend", "Correlation"],
    default="Bar comparison" if categorical and numeric else "Histogram",
)

if chart_type == "Histogram" and numeric:
    x = st.selectbox("Measure", numeric)
    st.plotly_chart(histogram(df, x), width="stretch")
    st.caption("Use this view to understand concentration, spread and unusual values.")

elif chart_type == "Bar comparison" and categorical and numeric:
    c1, c2 = st.columns(2)
    x = c1.selectbox("Business dimension", categorical)
    y = c2.selectbox("Measure", numeric)
    grouped = (
        df.groupby(x, dropna=False)[y].sum()
        .reset_index()
        .sort_values(y, ascending=False)
        .head(30)
    )
    st.plotly_chart(
        bar_chart(grouped, x, y, f"{y.replace('_', ' ').title()} by {x.replace('_', ' ').title()}", horizontal=True),
        width="stretch",
    )

elif chart_type == "Scatter relationship" and len(numeric) >= 2:
    c1, c2 = st.columns(2)
    x = c1.selectbox("X measure", numeric)
    y = c2.selectbox("Y measure", [c for c in numeric if c != x])
    st.plotly_chart(scatter_chart(df, x, y), width="stretch")
    st.caption("The trend line helps identify whether the two measures move together.")

elif chart_type == "Time trend" and dates and numeric:
    c1, c2 = st.columns(2)
    date = c1.selectbox("Time field", dates)
    metric = c2.selectbox("Measure", numeric)
    ts = time_series_summary(df, date, metric)
    st.plotly_chart(line_chart(ts, date, "sum", f"{metric.replace('_', ' ').title()} over time"), width="stretch")

elif chart_type == "Correlation":
    corr = correlation_matrix(df)
    if corr.empty:
        st.warning("At least two numeric columns are required.")
    else:
        st.plotly_chart(correlation_heatmap(corr), width="stretch")
else:
    st.warning("This visualization needs compatible columns in the current dataset.")
