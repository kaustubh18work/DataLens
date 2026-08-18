from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AnalysisPlan:
    intent: str
    tools: list[str]
    parameters: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


@dataclass
class ToolResult:
    tool: str
    success: bool
    data: Any = None
    evidence: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class AnalystResponse:
    question: str
    answer: str
    plan: AnalysisPlan
    tool_results: list[ToolResult]
    confidence: str
    assumptions: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    visualization: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
