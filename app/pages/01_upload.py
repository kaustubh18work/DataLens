import streamlit as st

from app.components.ui import page_header, dataset_context

from src.ingestion.file_detector import detect_file_type
from src.ingestion.loaders import load_tabular_file
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score
from src.cleaning.cleaning_pipeline import clean_basic
from src.storage.parquet_store import write_parquet
from src.catalog.catalog import DataCatalog
from src.lineage.lineage import LineageStore
from src.persistence.artifacts import ArtifactStore
from src.security.file_security import validate_upload
from src.core.security import validate_filename

page_header(
    "Data & Upload",
    "Bring business data into a governed analytical workspace without changing the original source.",
    "📂",
)

uploaded = st.file_uploader(
    "Upload a dataset",
    type=["csv", "xlsx", "xls", "json", "parquet", "pdf"],
    help="Supported formats: CSV, Excel, JSON, Parquet and PDF.",
)

if not uploaded:
    st.info("Upload a file to start profiling and analysis.")
    st.stop()

raw_bytes = uploaded.getvalue()
validate_upload(uploaded.name, len(raw_bytes))
safe_name = validate_filename(uploaded.name)
file_type = detect_file_type(safe_name)

if file_type == "pdf":
    from src.parsing.pdf_pipeline import extract_pdf
    result = extract_pdf(raw_bytes)
    st.subheader("PDF extraction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages", result.pages)
    c2.metric("Tables found", len(result.tables))
    c3.metric("Text characters", f"{len(result.text):,}")
    for warning in result.warnings:
        st.warning(warning)
    if result.tables:
        table_names = [
            f"Table {i + 1} · {len(t):,} rows × {len(t.columns):,} columns"
            for i, t in enumerate(result.tables)
        ]
        selected = st.selectbox("Select extracted table", range(len(result.tables)), format_func=lambda i: table_names[i])
        df = result.tables[selected].copy()
    else:
        st.text_area("Extracted text preview", result.text[:10000], height=300)
        st.warning("No structured table was extracted from this PDF.")
        st.stop()
else:
    df = load_tabular_file(uploaded, file_type)

source_hash = ArtifactStore.hash_bytes(raw_bytes)
if st.session_state.get("datalens_source_hash") != source_hash:
    for key in ["datalens_cleaned_df", "datalens_dataset_id", "datalens_artifact_path"]:
        st.session_state.pop(key, None)

    st.session_state["datalens_raw_df"] = df.copy()
    st.session_state["datalens_dataset_name"] = safe_name
    st.session_state["datalens_file_type"] = file_type
    st.session_state["datalens_source_hash"] = source_hash

    artifact = ArtifactStore().save_bytes(
        raw_bytes, file_type, safe_name,
        {"rows": len(df), "columns": list(df.columns)},
    )
    st.session_state["datalens_artifact_path"] = artifact.path

    source_quality = calculate_quality_score(df)
    catalog_record = DataCatalog().register(
        safe_name, file_type, len(df), list(df.columns), raw_bytes,
        quality_score=source_quality["score"],
    )
    LineageStore().record(
        catalog_record.dataset_id, "ingestion", "source_registered",
        output_reference=artifact.path, parameters={"file_type": file_type},
    )
    st.session_state["datalens_dataset_id"] = catalog_record.dataset_id
else:
    st.session_state["datalens_raw_df"] = df.copy()
    st.session_state["datalens_dataset_name"] = safe_name
    st.session_state["datalens_file_type"] = file_type
    if "datalens_artifact_path" not in st.session_state:
        matches = [r for r in ArtifactStore().list() if r.get("sha256") == source_hash]
        if matches:
            st.session_state["datalens_artifact_path"] = matches[-1]["path"]

dataset_context(df)

profile = profile_dataframe(df)
quality = calculate_quality_score(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Source rows", f"{profile['rows']:,}")
c2.metric("Columns", f"{profile['columns']:,}")
c3.metric("Duplicate rows", f"{profile['duplicate_rows']:,}")
c4.metric("Quality score", f"{quality['score']:.1f}/100")

st.subheader("Source preview")
st.dataframe(df.head(100), width="stretch", hide_index=True)

st.subheader("Column intelligence")
profile_display = profile["column_profile"].copy()
profile_display["semantic_type"] = profile_display["semantic_type"].str.replace("_", " ").str.title()
st.dataframe(profile_display, width="stretch", hide_index=True)

if st.button("Create analytical dataset", type="primary"):
    cleaned, changes = clean_basic(df)
    st.session_state["datalens_cleaned_df"] = cleaned
    output = write_parquet(
        cleaned,
        f"data/processed/{safe_name.rsplit('.', 1)[0]}_clean.parquet",
    )
    LineageStore().record(
        st.session_state["datalens_dataset_id"], "cleaning", "conservative_cleaning",
        input_reference=st.session_state.get("datalens_artifact_path"),
        output_reference=str(output),
        parameters=changes,
    )
    st.success(f"Analytical dataset created: {len(cleaned):,} rows.")
    st.dataframe(cleaned.head(100), width="stretch", hide_index=True)
