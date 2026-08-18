from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProfileResponse(BaseModel):
    rows: int
    columns: int
    missing_cells: int
    duplicate_rows: int


class QualityResponse(BaseModel):
    score: float
    components: dict[str, float]
    weights: dict[str, float]
    findings: list[dict[str, Any]]
    summary: str
    failed_checks: int


class AnalyzeResponse(BaseModel):
    profile: ProfileResponse
    quality: QualityResponse


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    use_llm: bool = False


class AskResponse(BaseModel):
    question: str
    answer: str
    confidence: str
    intent: str
    tools: list[str]
    limitations: list[str]
    assumptions: list[str]
    visualization: dict[str, Any] | None = None
    quality: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
