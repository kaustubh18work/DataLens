from __future__ import annotations

from io import BytesIO

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import MAX_UPLOAD_BYTES, app


client = TestClient(app)


def csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def valid_csv() -> bytes:
    return csv_bytes(
        pd.DataFrame(
            {
                "region": ["West", "East", "North"],
                "revenue": [100.0, 200.0, 300.0],
            }
        )
    )


def test_analyze_accepts_excel():
    buffer = BytesIO()

    pd.DataFrame(
        {
            "region": ["West", "East", "North"],
            "revenue": [100.0, 200.0, 300.0],
        }
    ).to_excel(buffer, index=False)

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.xlsx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["profile"]["rows"] == 3
    assert body["profile"]["columns"] == 2
    assert body["quality"]["score"] == 100.0


def test_analyze_accepts_parquet():
    buffer = BytesIO()

    pd.DataFrame(
        {
            "region": ["West", "East", "North"],
            "revenue": [100.0, 200.0, 300.0],
        }
    ).to_parquet(buffer, index=False)

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.parquet",
                buffer.getvalue(),
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["profile"]["rows"] == 3
    assert body["profile"]["columns"] == 2


def test_analyze_rejects_malformed_csv():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "broken.csv",
                b"\xff\xfe\x00\x00\xff",
                "text/csv",
            )
        },
    )

    assert response.status_code == 422


def test_analyze_rejects_empty_dataset():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "empty.csv",
                b"region,revenue\n",
                "text/csv",
            )
        },
    )

    assert response.status_code == 422


def test_analyze_rejects_upload_over_size_limit():
    oversized = b"x" * (MAX_UPLOAD_BYTES + 1)

    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.csv",
                oversized,
                "text/csv",
            )
        },
    )

    assert response.status_code == 413


def test_analyze_sanitizes_path_traversal_filename():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "../../dataset.csv",
                valid_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200


def test_analyze_rejects_unknown_extension_even_with_csv_content():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.exe",
                valid_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 415


def test_ask_rejects_empty_question():
    response = client.post(
        "/api/v1/ask",
        files={
            "file": (
                "dataset.csv",
                valid_csv(),
                "text/csv",
            )
        },
        data={
            "question": "",
            "use_llm": "false",
        },
    )

    assert response.status_code == 422


def test_ask_rejects_question_over_maximum_length():
    response = client.post(
        "/api/v1/ask",
        files={
            "file": (
                "dataset.csv",
                valid_csv(),
                "text/csv",
            )
        },
        data={
            "question": "x" * 2001,
            "use_llm": "false",
        },
    )

    assert response.status_code == 422


def test_ask_deterministic_mode_does_not_require_llm():
    response = client.post(
        "/api/v1/ask",
        files={
            "file": (
                "dataset.csv",
                valid_csv(),
                "text/csv",
            )
        },
        data={
            "question": "Which region has the highest revenue?",
            "use_llm": "false",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["question"] == "Which region has the highest revenue?"
    assert body["answer"]
    assert body["quality"]
    assert body["quality"]["score"] == 100.0
