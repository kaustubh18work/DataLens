import pandas as pd
from pathlib import Path
from src.api.service import analyze_dataset, ask_dataset
from src.core.security import is_safe_sql, validate_filename
from src.health.healthcheck import health_report
from src.persistence.reproducibility import config_hash


def test_service_analysis():
    df = pd.DataFrame({"revenue": [100, 200, 300]})
    result = analyze_dataset(df)
    assert result["profile"]["rows"] == 3
    assert "quality" in result


def test_service_question():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=6, freq="ME"),
        "revenue": [100, 110, 120, 130, 140, 150],
    })
    result = ask_dataset(df, "Show the revenue trend", use_llm=False)
    assert result["intent"] == "trend_analysis"


def test_security():
    assert is_safe_sql("SELECT * FROM dataset")
    assert not is_safe_sql("DROP TABLE dataset")
    assert validate_filename("../../evil.csv") == "evil.csv"


def test_health():
    result = health_report()
    assert result["status"] in {"ok", "error"}
    assert "dependencies" in result
    assert "failed_dependencies" in result


def test_config_hash_stable():
    assert config_hash({"b": 2, "a": 1}) == config_hash({"a": 1, "b": 2})


def test_csv_preserves_identifier_format_until_cleaning():
    from io import BytesIO
    from src.ingestion.loaders import load_tabular_file
    from src.cleaning.cleaning_pipeline import clean_basic

    raw = b'id,revenue\n001,"1,200"\n002,"1,300"\n'
    df = load_tabular_file(BytesIO(raw), 'csv')
    assert df['id'].iloc[0] == '001'

    cleaned, _ = clean_basic(df)
    assert cleaned['id'].iloc[0] == '001'


def test_cleaning_makes_duplicate_normalized_columns_unique():
    from src.cleaning.cleaning_pipeline import clean_basic

    df = pd.DataFrame([[1, 2]], columns=['Customer ID', 'customer-id'])
    cleaned, _ = clean_basic(df)
    assert len(set(cleaned.columns)) == 2
    assert list(cleaned.columns) == ['customer_id', 'customer_id_2']


def test_artifact_store_sanitizes_path_traversal(tmp_path):
    from src.persistence.artifacts import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")

    record = store.save_bytes(
        b"safe artifact",
        "report",
        "../../evil.txt",
    )

    assert record.path.startswith(str((tmp_path / "artifacts").resolve()))
    assert Path(record.path).name.endswith("_evil.txt")
    assert (tmp_path / "artifacts" / Path(record.path).name).exists()


def test_artifact_store_rejects_empty_filename(tmp_path):
    from src.persistence.artifacts import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")

    try:
        store.save_bytes(b"data", "report", "")
    except ValueError as exc:
        assert "filename" in str(exc).lower()
    else:
        raise AssertionError("Expected invalid artifact filename to be rejected")
