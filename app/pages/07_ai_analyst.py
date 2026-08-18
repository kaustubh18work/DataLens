import html

import pandas as pd
import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "AI Data Analyst",
    "Ask business questions in natural language. DataLens calculates the evidence first, then explains the result clearly.",
    "🧠",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

question = st.text_area(
    "What would you like to know?",
    placeholder=(
        "Examples:\n"
        "• Which region generated the highest profit?\n"
        "• Show the revenue trend over time.\n"
        "• Which products contribute most to revenue?\n"
        "• Predict revenue for the next 6 months.\n"
        "• Predict profit for the next 12 months.\n"
        "• Forecast sales for the next 5 years.\n"
        "• What happens to profit in 2 years if the current trend continues?\n"
        "• Are there unusual transactions?"
    ),
    height=120,
)

use_llm = st.checkbox(
    "Use AI to improve the wording",
    value=True,
    help="Calculations remain deterministic. AI only turns the calculated evidence into business language.",
)

if st.button("Analyze question", type="primary") and question.strip():
    from src.ai.agent import run_analyst
    from src.visualization.charts import (
        bar_chart, correlation_heatmap, forecast_chart, line_chart
    )

    with st.spinner("Analyzing the dataset..."):
        result = run_analyst(question, df, use_llm=use_llm)

    st.subheader("Answer")
    st.markdown(
        f"""<div class="dl-answer">
        <div class="dl-kicker">Business answer</div>
        <div style="font-size:1.12rem; line-height:1.65; margin-top:.55rem;">
        {html.escape(result.answer).replace(chr(10), '<br>')}
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    c1.metric("Confidence", result.confidence.title())
    c2.metric("Records analyzed", f"{len(df):,}")

    viz = result.visualization
    if viz:
        st.subheader("Visual answer")
        try:
            if viz["type"] == "bar":
                chart_df = pd.DataFrame(viz["data"]).head(10)
                st.plotly_chart(
                    bar_chart(
                        chart_df, viz["x"], "sum",
                        f"Top contributors to {viz['y'].replace('_', ' ').title()}",
                        horizontal=True,
                    ),
                    width="stretch",
                )
            elif viz["type"] == "line":
                chart_df = pd.DataFrame(viz["data"])
                st.plotly_chart(
                    line_chart(chart_df, viz["x"], viz["y"], viz["title"]),
                    width="stretch",
                )
            elif viz["type"] == "forecast":
                st.plotly_chart(
                    forecast_chart(
                        pd.DataFrame(viz["historical"]),
                        pd.DataFrame(viz["forecast"]),
                        viz["date_column"],
                        viz["metric"],
                    ),
                    width="stretch",
                )
            elif viz["type"] == "correlation":
                st.plotly_chart(
                    correlation_heatmap(pd.DataFrame(viz["data"])),
                    width="stretch",
                )
        except (KeyError, ValueError, TypeError) as exc:
            st.info(f"A chart could not be rendered for this question: {exc}")

    st.subheader("Supporting evidence")
    successful = [r for r in result.tool_results if r.success]
    if successful:
        for item in successful:
            data = item.data
            if item.tool in {"run_group_ranking", "run_root_cause"}:
                evidence_df = pd.DataFrame(data.get("drivers", []))
                if not evidence_df.empty:
                    evidence_df = evidence_df.head(10).rename(columns={
                        "sum": "total_value",
                        "mean": "average_value",
                        "count": "records",
                        "share_pct": "share_percent",
                    })
                    st.dataframe(evidence_df, width="stretch", hide_index=True)
            elif item.tool == "run_anomaly_scan":
                c1, c2 = st.columns(2)
                c1.metric("Unusual records", f"{data['anomaly_count']:,}")
                c2.metric("Dataset share", f"{data['anomaly_percentage']:.1f}%")
            elif item.tool == "run_trend":
                c1, c2, c3 = st.columns(3)
                c1.metric("Direction", data["direction"].title())
                c2.metric("First period", f"{data['first_period_value']:,.2f}")
                c3.metric("Latest period", f"{data['last_period_value']:,.2f}")
            elif item.tool == "run_forecast":
                st.subheader("Future outlook")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Forecast horizon", data.get("horizon_label", "User selected"))
                change = data.get("projected_change_pct")
                m2.metric(
                    "Projected change",
                    f"{change:+.1f}%" if isinstance(change, (int, float)) else "—",
                )
                m3.metric("Forecast confidence", str(data.get("confidence_level", "moderate")).title())
                m4.metric("Historical periods", f"{data.get('historical_periods', 0):,}")

                st.caption(data.get("uncertainty_note", "Forecast uncertainty increases with prediction distance."))

                forecast_df = pd.DataFrame(data["forecast"]).copy()
                if not forecast_df.empty:
                    st.dataframe(forecast_df, width="stretch", hide_index=True)

                annual = pd.DataFrame(data.get("annual_summary", []))
                if len(annual) > 1:
                    st.markdown("**Strategic annual outlook**")
                    st.dataframe(annual, width="stretch", hide_index=True)

    if result.limitations:
        with st.expander("Analysis notes"):
            for note in result.limitations:
                st.caption(note)
