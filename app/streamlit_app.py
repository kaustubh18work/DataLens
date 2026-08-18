import streamlit as st
import pandas as pd

from app.components.ui import page_header, dataset_context

st.set_page_config(
    page_title="DataLens AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

page_header(
    "DataLens AI",
    "A professional workspace for business analytics, data science, AI-assisted analysis and decision support.",
    "📊",
)

df = st.session_state.get("datalens_cleaned_df")
raw = st.session_state.get("datalens_raw_df")
name = st.session_state.get("datalens_dataset_name")

if df is None:
    st.markdown(
        """
        <div class="dl-card">
          <h3>Start with your business data</h3>
          <p class="dl-muted">
            Upload a CSV, Excel, JSON, Parquet or PDF file. DataLens will profile it,
            assess quality, identify business fields and prepare the analytical workspace.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Open **Data & Upload** from the sidebar to begin.")
    st.stop()

dataset_context(df)

from src.analytics.kpis import calculate_kpis
from src.analytics.insights import generate_basic_insights
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score

profile = profile_dataframe(df)
quality = calculate_quality_score(df)
kpis = calculate_kpis(df)

st.subheader("Dataset at a glance")
cols = st.columns(4)
cols[0].metric("Analytical rows", f"{len(df):,}", f"{len(df) - (len(raw) if raw is not None else len(df)):+,} vs source")
cols[1].metric("Columns", f"{len(df.columns):,}")
cols[2].metric("Data quality", f"{quality['score']:.1f}/100")
cols[3].metric("Missing cells", f"{profile['missing_cells']:,}")

st.subheader("Business performance")
if kpis.empty:
    st.info("No numeric business metrics were detected.")
else:
    metric_cols = st.columns(min(4, len(kpis)))
    for i, (_, row) in enumerate(kpis.head(4).iterrows()):
        metric_cols[i].metric(
            row["metric"].replace("_", " ").title(),
            f"{row['total']:,.2f}",
            f"Average {row['average']:,.2f}",
        )

left, right = st.columns([1.5, 1])
with left:
    st.subheader("Key business findings")
    insights = generate_basic_insights(df, quality["score"])
    if insights:
        for item in insights[:5]:
            st.markdown(
                f"""<div class="dl-insight"><strong>{item['title']}</strong><br>
                <span class="dl-muted">{item['message']}</span></div>""",
                unsafe_allow_html=True,
            )
    else:
        st.success("No major automated data-quality issues were identified.")

with right:
    st.subheader("Data health")
    st.metric("Duplicate rows", f"{profile['duplicate_rows']:,}")
    st.metric("Memory footprint", f"{profile['memory_mb']:.2f} MB")
    st.metric("Unique columns", f"{len(df.columns):,}")

st.subheader("File information")
file_info = pd.DataFrame([{
    "file": name or "Current dataset",
    "format": st.session_state.get("datalens_file_type", "unknown").upper(),
    "source_rows": len(raw) if raw is not None else len(df),
    "analytical_rows": len(df),
    "columns": len(df.columns),
    "quality_score": round(float(quality["score"]), 2),
    "missing_cells": profile["missing_cells"],
    "duplicates": profile["duplicate_rows"],
}])
st.dataframe(file_info, width="stretch", hide_index=True)

st.subheader("Recommended workflow")
st.markdown(
    "**Data & Upload → Overview → Visual Analytics → Statistics → Insights → "
    "Machine Learning → AI Analyst → Governance → What-If → Reports → Export Center**"
)
