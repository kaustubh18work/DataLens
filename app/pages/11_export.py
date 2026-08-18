import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Export Center",
    "Take the cleaned analytical data and business outputs into Excel, Power BI or other reporting workflows.",
    "📤",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_name = st.session_state.get("datalens_dataset_name", "datalens_dataset")
dataset_context(df)

from src.exports import build_excel_workbook, build_powerbi_package

excel_bytes = build_excel_workbook(df, dataset_name)
powerbi_bytes = build_powerbi_package(df, dataset_name)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """<div class="dl-card"><h3>📗 Excel workbook</h3>
        <p class="dl-muted">Includes analytical data, KPI summary, data dictionary and quality information.</p></div>""",
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download Excel workbook",
        excel_bytes,
        file_name=f"{dataset_name.rsplit('.', 1)[0]}_datalens.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

with c2:
    st.markdown(
        """<div class="dl-card"><h3>📊 Power BI-ready package</h3>
        <p class="dl-muted">A clean ZIP containing analytical CSV data plus field definitions, KPI documentation and quality metadata.</p></div>""",
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download Power BI package",
        powerbi_bytes,
        file_name=f"{dataset_name.rsplit('.', 1)[0]}_powerbi_ready.zip",
        mime="application/zip",
        type="primary",
    )

st.subheader("Recommended workflow")
st.markdown(
    "1. Download the Excel workbook for business review.  "
    "2. Import `analytical_dataset.csv` from the Power BI package into Power BI.  "
    "3. Use the included data dictionary and KPI summary when building the semantic model."
)

st.subheader("Analytical CSV")
st.download_button(
    "Download cleaned CSV",
    df.to_csv(index=False),
    file_name=f"{dataset_name.rsplit('.', 1)[0]}_clean.csv",
    mime="text/csv",
)
