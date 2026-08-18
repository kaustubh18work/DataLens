import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Data Governance",
    "Understand privacy signals, identifiers, data quality and dataset registration before sharing or modeling data.",
    "🛡️",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.privacy.pii import detect_pii
from src.catalog.catalog import DataCatalog
from src.profiling.semantic_types import infer_semantic_types
from src.quality.quality_score import calculate_quality_score

pii = detect_pii(df)
semantic = infer_semantic_types(df)
quality = calculate_quality_score(df)

high_risk = int((pii["risk"] == "high").sum())
pii_fields = int(pii["pii_types"].map(bool).sum())
identifiers = sum(v == "identifier" for v in semantic.values())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Governance score", f"{quality['score']:.1f}/100")
c2.metric("PII signals", pii_fields)
c3.metric("High-risk fields", high_risk)
c4.metric("Identifiers", identifiers)

st.subheader("Privacy review")
display = pii.copy()
display["PII detected"] = display["pii_types"].apply(
    lambda x: ", ".join(x).replace("_", " ").title() if x else "None detected"
)
display = display.drop(columns=["pii_types"])
st.dataframe(display, width="stretch", hide_index=True)

if high_risk:
    st.warning("Review high-risk fields before exporting or sharing the dataset.")
else:
    st.success("No high-risk PII fields were detected by the current rules.")

st.subheader("Data catalog")
records = DataCatalog().list()
if records:
    catalog_df = __import__("pandas").DataFrame(records)
    st.dataframe(catalog_df, width="stretch", hide_index=True)
else:
    st.info("No datasets have been registered yet.")
