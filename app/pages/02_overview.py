import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Executive Overview",
    "A decision-ready view of performance, trends, data health and the most useful visual analyses.",
    "📊",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.analytics.kpis import calculate_kpis
from src.analytics.eda import numeric_summary
from src.analytics.correlation import correlation_matrix
from src.analytics.insights import generate_basic_insights
from src.analytics.trend_insights import trend_summary
from src.quality.quality_score import calculate_quality_score
from src.visualization.charts import line_chart

quality = calculate_quality_score(df)
kpis = calculate_kpis(df)

if kpis.empty:
    st.info("No numeric business metrics were detected.")
else:
    cols = st.columns(min(4, len(kpis)))
    for i, (_, row) in enumerate(kpis.head(4).iterrows()):
        cols[i].metric(
            row["metric"].replace("_", " ").title(),
            f"{row['total']:,.2f}",
            f"Average {row['average']:,.2f}",
        )

st.subheader("What stands out")
insights = generate_basic_insights(df, quality["score"])
if insights:
    for insight in insights[:6]:
        st.markdown(
            f"""<div class="dl-insight"><strong>{insight['title']}</strong><br>
            {insight['message']}<br><span class="dl-muted">{insight['evidence']}</span></div>""",
            unsafe_allow_html=True,
        )
else:
    st.success("No major automated issues were identified.")

dates = list(df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns)
numeric = list(df.select_dtypes(include="number").columns)

if dates and numeric:
    st.subheader("Performance trend")
    c1, c2 = st.columns(2)
    date_col = c1.selectbox("Time field", dates)
    metric = c2.selectbox("Business metric", numeric)
    try:
        trend = trend_summary(df, date_col, metric)
        c1, c2 = st.columns(2)
        c1.metric("Trend", trend["direction"].title())
        if trend["overall_change_pct"] is not None:
            c2.metric("First → latest change", f"{trend['overall_change_pct']:.1f}%")
        st.plotly_chart(
            line_chart(trend["series"], date_col, metric,
                       f"{metric.replace('_', ' ').title()} over time"),
            width="stretch",
        )
    except ValueError as exc:
        st.warning(str(exc))

left, right = st.columns([1.15, 1])
with left:
    st.subheader("Numeric performance profile")
    summary = numeric_summary(df)
    st.dataframe(summary, width="stretch", hide_index=True)
with right:
    st.subheader("Data quality")
    st.metric("Overall quality", f"{quality['score']:.1f}/100")
    st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

st.subheader("Relationships between measures")
corr = correlation_matrix(df)
if corr.empty:
    st.info("At least two numeric measures are needed for correlation analysis.")
else:
    st.dataframe(corr.round(3), width="stretch")
