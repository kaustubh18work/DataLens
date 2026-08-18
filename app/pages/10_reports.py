import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Professional Reports",
    "Create a business-ready written report from the same deterministic analytical outputs used throughout DataLens.",
    "📄",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score
from src.analytics.kpis import calculate_kpis
from src.analytics.insights import generate_basic_insights
from src.reports.professional_report import build_report_markdown, write_report

profile = profile_dataframe(df)
quality = calculate_quality_score(df)
kpis = calculate_kpis(df)
insights = generate_basic_insights(df, quality["score"])

content = build_report_markdown(
    st.session_state.get("datalens_dataset_name", "Current DataLens Dataset"),
    profile, quality, insights, kpis,
)

st.subheader("Report preview")
st.markdown(content)

st.download_button(
    "Download Markdown report",
    content,
    file_name="datalens_analysis_report.md",
    mime="text/markdown",
    type="primary",
)
write_report(content, "reports/generated/datalens_analysis_report.md")
