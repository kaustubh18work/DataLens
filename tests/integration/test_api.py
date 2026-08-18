from __future__ import annotations

from io import BytesIO

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import app


client = TestClient(app)


def dataset_csv() -> bytes:
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, 200.0, 300.0],
    })

    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def degraded_dataset_csv() -> bytes:
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "ok"
    assert body["service"] == "datalens-ai"
    assert body["version"] == "0.1.0"


def test_version_endpoint():
    response = client.get("/api/v1/version")

    assert response.status_code == 200
    assert response.json()["version"] == "0.1.0"


def test_analyze_endpoint_exposes_quality_governance():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.csv",
                degraded_dataset_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert "profile" in body
    assert "quality" in body

    quality = body["quality"]

    assert quality["score"] < 99.5
    assert quality["components"]["completeness"] < 100
    assert quality["failed_checks"] >= 1


def test_ask_endpoint_exposes_ai_quality_context():
    response = client.post(
        "/api/v1/ask",
        files={
            "file": (
                "dataset.csv",
                degraded_dataset_csv(),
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

    assert body["answer"]
    assert body["confidence"]

    quality = body["quality"]

    assert quality["score"] < 99.5
    assert quality["weakest_dimension"] == "completeness"
    assert quality["weakest_dimension_score"] == 83.33
    assert quality["affected_dimensions"] == ["completeness"]

    assert "⚠️" in body["answer"]


def test_analyze_rejects_unsupported_file_type():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.txt",
                b"hello",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415


def test_analyze_rejects_empty_file():
    response = client.post(
        "/api/v1/analyze",
        files={
            "file": (
                "dataset.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400
