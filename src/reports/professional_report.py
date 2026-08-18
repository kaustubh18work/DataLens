from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_report_markdown(
    dataset_name: str,
    profile: dict,
    quality: dict,
    insights: list[dict],
    kpis: pd.DataFrame,
) -> str:
    lines = [
        "# DataLens AI — Data Analysis Report",
        "",
        "## Dataset",
        f"**Name:** {dataset_name}",
        f"**Rows:** {profile['rows']:,}",
        f"**Columns:** {profile['columns']:,}",
        f"**Duplicate rows:** {profile['duplicate_rows']:,}",
        f"**Missing cells:** {profile['missing_cells']:,}",
        "",
        "## Data Quality",
        f"**Overall score:** {quality['score']:.2f}/100",
        "",
        "## Key Findings",
    ]

    if insights:
        for item in insights:
            lines.append(
                f"- **{item['title']}** — {item['message']} "
                f"Evidence: {item['evidence']}"
            )
    else:
        lines.append("- No automatic findings were generated.")

    lines += ["", "## KPI Summary", ""]
    if not kpis.empty:
        lines.append(kpis.to_markdown(index=False))
    else:
        lines.append("No numeric KPI candidates were detected.")

    lines += [
        "",
        "## Governance",
        "This report is generated from deterministic analytical outputs. AI-generated narrative must remain grounded in those outputs.",
    ]
    return "\n".join(lines)


def write_report(content: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
