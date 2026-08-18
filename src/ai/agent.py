from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.ai import tools
from src.ai.llm import LLMUnavailable, generate_with_openai
from src.ai.models import AnalystResponse, ToolResult
from src.ai.planner import plan_analysis
from src.ai.tool_registry import ToolRegistry
from src.ai.validation import validate_numeric_claims
from src.ai.quality_context import apply_quality_warning
from src.ai.quality_context import build_quality_context
from src.quality.quality_score import calculate_quality_score


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("inspect_schema", tools.inspect_schema)
    registry.register("run_kpis", tools.run_kpis)
    registry.register("run_descriptive_statistics", tools.run_descriptive_statistics)
    registry.register("run_correlation", tools.run_correlation)
    registry.register("run_anomaly_scan", tools.run_anomaly_scan)
    registry.register("run_multivariate_anomaly_scan", tools.run_multivariate_anomaly_scan)
    registry.register("run_trend", tools.run_trend)
    registry.register("run_root_cause", tools.run_root_cause)
    registry.register("run_group_ranking", tools.run_group_ranking)
    registry.register("run_forecast", tools.run_forecast)
    registry.register("run_sql", tools.run_sql)
    return registry


def _fmt_number(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.2f}" if abs(float(value)) < 1_000_000 else f"{value:,.0f}"
    return str(value)


def _deterministic_answer(question: str, results: list[ToolResult]) -> str:
    successful = [r for r in results if r.success]
    if not successful:
        return "I could not complete this analysis from the available data."

    first = successful[0]
    data = first.data

    if first.tool in {"run_group_ranking", "run_root_cause"}:
        drivers = data.get("drivers", [])
        dimension = data.get("dimension", "dimension")
        metric = data.get("metric", "metric")
        if drivers:
            top = drivers[0]
            group = top.get(dimension, "the leading group")
            share = top.get("share_pct")
            value = top.get("sum", 0)
            share_text = f", representing {share:.1f}% of the total" if isinstance(share, (int, float)) else ""
            return (
                f"{group} is the strongest contributor for {metric}. "
                f"It generated {_fmt_number(value)}{share_text}. "
                f"This makes {group} the main area to examine when looking for the biggest business contribution."
            )
        return f"No meaningful contribution pattern was identified for {metric} across {dimension}."

    if first.tool == "run_trend":
        change = data.get("overall_change_pct")
        direction = str(data.get("direction", "stable"))
        if isinstance(change, (int, float)):
            return (
                f"{data.get('metric', 'The selected metric').replace('_', ' ').title()} "
                f"is {direction}, changing by approximately {abs(change):.1f}% "
                f"from the first to the latest observed period."
            )
        return f"The selected metric shows a {direction} trend over the available periods."

    if first.tool == "run_forecast":
        forecast = data.get("forecast", [])
        metric = data.get("metric", "the selected metric")
        horizon = data.get("horizon_label", f"{data.get('periods', 6)} months")
        if forecast:
            values = [float(x[metric]) for x in forecast if x.get(metric) is not None]
            if values:
                last_value = values[-1]
                change = data.get("projected_change_pct")
                change_text = f" The projected change from the latest actual is about {change:.1f}%." if isinstance(change, (int, float)) else ""
                risk = "higher uncertainty" if data.get("confidence_level") == "lower" else "moderate uncertainty"
                metric_name = metric.replace("_", " ").title()
                return (
                    f"{metric_name} is projected over the next {horizon} using historical monthly patterns. "
                    f"The projected end level is approximately {_fmt_number(last_value)}.{change_text} "
                    f"This {horizon} outlook carries {risk}, so it should be treated as a planning estimate rather than a guarantee.\n\n"
                    f"Recommended action plan:\n"
                    f"• Near term: compare actual performance with the forecast and investigate material deviations.\n"
                    f"• Mid horizon: act on the strongest business drivers and protect the KPI from emerging risks.\n"
                    f"• End of horizon: reforecast with newly observed data and revise the operating plan.\n\n"
                    f"Future decision rule: continue, adjust, or stop the current strategy based on the KPI's actual-versus-forecast performance."
                )

    if first.tool == "run_anomaly_scan":
        return (
            f"{data['anomaly_count']:,} unusual records were identified in "
            f"{data['column'].replace('_', ' ')} ({data['anomaly_percentage']:.1f}% of the dataset). "
            "These records are worth reviewing before making operational decisions."
        )

    if first.tool == "run_kpis":
        kpis = data.get("kpis", [])
        if kpis:
            top = kpis[0]
            return (
                f"The dataset contains {len(kpis)} measurable business fields. "
                f"The primary detected metric is {top['metric'].replace('_', ' ')} "
                f"with a total of {_fmt_number(top['total'])}."
            )

    if first.tool == "run_correlation":
        return "The analysis calculated relationships between the available numeric measures. Review the correlation view to identify the strongest positive and negative relationships."

    if first.tool == "run_descriptive_statistics":
        return "The descriptive analysis summarizes the central tendency, spread and distribution of the available numeric measures."

    return "The requested analysis was completed using the available dataset evidence."


def _visualization_for(plan, results: list[ToolResult]) -> dict[str, Any] | None:
    successful = [r for r in results if r.success]
    if not successful:
        return None
    first = successful[0]
    if first.tool == "run_trend":
        return {
            "type": "line",
            "data": first.data.get("series", []),
            "x": first.data.get("date_column"),
            "y": first.data.get("metric"),
            "title": "Trend over time",
        }
    if first.tool in {"run_group_ranking", "run_root_cause"}:
        return {
            "type": "bar",
            "data": first.data.get("drivers", []),
            "x": first.data.get("dimension"),
            "y": first.data.get("metric"),
            "title": "Top contributors",
        }
    if first.tool == "run_forecast":
        return {
            "type": "forecast",
            "historical": first.data.get("historical", []),
            "forecast": first.data.get("forecast", []),
            "date_column": first.data.get("date_column"),
            "metric": first.data.get("metric"),
            "title": "Historical performance and forecast",
        }
    if first.tool == "run_correlation":
        return {"type": "correlation", "data": first.data.get("correlation", {}), "title": "Correlation between measures"}
    return None


def run_analyst(question: str, df: pd.DataFrame, use_llm: bool = True) -> AnalystResponse:
    quality = calculate_quality_score(df)

    plan = plan_analysis(question, df)
    registry = build_registry()
    results: list[ToolResult] = []

    for tool_name in plan.tools:
        try:
            function = registry.get(tool_name)
            data = function(df, **plan.parameters) if plan.parameters else function(df)
            results.append(ToolResult(
                tool=tool_name,
                success=True,
                data=data,
                evidence=[json.dumps(data, default=str)],
            ))
        except Exception as exc:  # noqa: BLE001 - isolate one tool failure from the analyst workflow
            results.append(ToolResult(tool=tool_name, success=False, error=str(exc)))

    quality_context = build_quality_context(quality)

    # Preserve the public quality-score contract while exposing the richer
    # AI quality context to downstream consumers.
    analyst_quality = {
        **quality,
        **quality_context,
    }

    evidence = {
        "question": question,
        "intent": plan.intent,
        "quality": quality_context,
        "results": [
            {
                "tool": r.tool,
                "success": r.success,
                "data": r.data,
                "error": r.error,
            }
            for r in results
        ],
    }

    answer = _deterministic_answer(question, results)
    answer = apply_quality_warning(answer, quality)
    confidence = "medium" if any(r.success for r in results) else "low"
    limitations: list[str] = []
    assumptions: list[str] = []

    if use_llm:
        try:
            answer = generate_with_openai(question, evidence)
            validation = validate_numeric_claims(answer, json.dumps(evidence, default=str))
            if not validation.valid:
                limitations.extend(validation.warnings)
                answer = _deterministic_answer(question, results)
                confidence = "medium"
            else:
                confidence = "high"
        except LLMUnavailable:
            limitations.append("AI narrative is unavailable, so DataLens used its grounded analytical response.")
        except Exception:  # noqa: BLE001 - final AI boundary must preserve deterministic fallback
            limitations.append("AI narrative was unavailable; DataLens returned the grounded analytical response.")

    if plan.rationale:
        assumptions.append(plan.rationale)

    return AnalystResponse(
        question=question,
        answer=answer,
        plan=plan,
        tool_results=results,
        confidence=confidence,
        assumptions=assumptions,
        limitations=limitations,
        visualization=_visualization_for(plan, results),
        quality=analyst_quality,
    )
