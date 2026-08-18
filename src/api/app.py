from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    AnalyzeResponse,
    AskResponse,
    HealthResponse,
)
from src.api.service import analyze_dataset, ask_dataset
from src.ingestion.file_detector import detect_file_type
from src.ingestion.loaders import load_tabular_file
from src.core.security import validate_filename


APP_VERSION = "0.1.0"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".xlsx",
    ".xls",
    ".parquet",
}


app = FastAPI(
    title="DataLens AI API",
    version=APP_VERSION,
    description=(
        "Production API for DataLens AI dataset profiling, "
        "quality governance and analytical reasoning."
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _load_dataframe(filename: str, content: bytes) -> pd.DataFrame:
    safe_name = validate_filename(filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Supported types: {supported}",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded file exceeds the 25 MB API limit.",
        )

    try:
        buffer = BytesIO(content)

        file_type = detect_file_type(safe_name)
        return load_tabular_file(buffer, file_type)

    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse uploaded dataset: {exc}",
        ) from exc

    raise HTTPException(
        status_code=415,
        detail="Unsupported dataset format.",
    )


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="datalens-ai",
        version=APP_VERSION,
    )


@app.get(
    "/api/v1/version",
)
def version() -> dict[str, str]:
    return {
        "service": "datalens-ai",
        "version": APP_VERSION,
    }


@app.post(
    "/api/v1/analyze",
    response_model=AnalyzeResponse,
)
async def analyze(
    file: UploadFile = File(...),
) -> dict:
    filename = file.filename or "dataset"

    content = await file.read()
    df = _load_dataframe(filename, content)

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail="Dataset contains no rows.",
        )

    return analyze_dataset(df)


@app.post(
    "/api/v1/ask",
    response_model=AskResponse,
)
async def ask(
    file: UploadFile = File(...),
    question: str = Form(..., min_length=1, max_length=2000),
    use_llm: bool = Form(False),
) -> dict:
    filename = file.filename or "dataset"

    content = await file.read()
    df = _load_dataframe(filename, content)

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail="Dataset contains no rows.",
        )

    return ask_dataset(
        df,
        question,
        use_llm=use_llm,
    )
