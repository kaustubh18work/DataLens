import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Insights & Root Cause",
    "Identify which business dimensions contribute most to a selected performance measure.",
    "💡",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.analytics.root_cause import rank_group_drivers
from src.visualization.charts import bar_chart

numeric = list(df.select_dtypes(include="number").columns)
categorical = list(df.select_dtypes(include=["object", "string", "category"]).columns)

if not numeric or not categorical:
    st.warning("This analysis needs at least one numeric measure and one categorical dimension.")
    st.stop()

c1, c2 = st.columns(2)
dimension = c1.selectbox("Business dimension", categorical)
metric = c2.selectbox("Measure", numeric)

result = rank_group_drivers(df, dimension, metric)

if result.empty:
    st.info("No group-level contribution could be calculated.")
else:
    top = result.iloc[0]
    st.subheader("What matters most")
    st.success(
        f"**{top[dimension]}** is the largest contributor to **{metric.replace('_', ' ')}**, "
        f"with {top['sum']:,.2f} in total value ({top['share_pct']:.1f}% of the overall total)."
    )
    st.plotly_chart(
        bar_chart(
            result.head(10), dimension, "sum",
            f"Top contributors to {metric.replace('_', ' ').title()}",
            horizontal=True,
        ),
        width="stretch",
    )
    display = result.rename(columns={
        "sum": "total_value", "mean": "average_value",
        "count": "records", "share_pct": "share_percent",
    })
    st.dataframe(display, width="stretch", hide_index=True)
