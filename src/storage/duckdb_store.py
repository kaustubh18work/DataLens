from __future__ import annotations

from pathlib import Path


def _duckdb():
    try:
        import duckdb
        return duckdb
    except ImportError as exc:
        raise RuntimeError("DuckDB is not installed. Install project dependencies first.") from exc


def create_database(db_path: str | Path):
    duckdb = _duckdb()
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def register_parquet_table(connection, table_name: str, parquet_path: str | Path) -> None:
    safe_name = table_name.replace('"', '""')
    safe_path = str(Path(parquet_path)).replace("'", "''")
    connection.execute(
        f'CREATE OR REPLACE VIEW "{safe_name}" AS SELECT * FROM read_parquet(\'{safe_path}\')'
    )
