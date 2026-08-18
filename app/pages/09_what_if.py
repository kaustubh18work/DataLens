import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "What-If Scenarios",
    "Test transparent business assumptions without changing the original analytical dataset.",
    "🧪",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.scenarios.what_if import apply_numeric_scenario, scenario_delta
from src.visualization.charts import bar_chart

numeric = list(df.select_dtypes(include="number").columns)
if not numeric:
    st.warning("No numeric measures are available for scenario analysis.")
    st.stop()

c1, c2 = st.columns(2)
metric = c1.selectbox("Business outcome to evaluate", numeric)
adjust_column = c2.selectbox("Measure to change", numeric)
change = st.slider("Percentage adjustment", -50.0, 100.0, 10.0, 1.0)

st.caption(
    f"Scenario: change **{adjust_column.replace('_', ' ')}** by **{change:+.0f}%** "
    f"and evaluate the impact on **{metric.replace('_', ' ')}**."
)

if st.button("Run scenario", type="primary"):
    scenario = apply_numeric_scenario(df, {adjust_column: change})
    delta = scenario_delta(df, scenario, metric)

    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline", f"{delta['baseline_total']:,.2f}")
    c2.metric("Scenario", f"{delta['scenario_total']:,.2f}")
    c3.metric("Change", f"{delta['percentage_delta']:.1f}%" if delta["percentage_delta"] is not None else "N/A")

    if delta["absolute_delta"] > 0:
        st.success("The scenario increases the selected business outcome.")
    elif delta["absolute_delta"] < 0:
        st.warning("The scenario reduces the selected business outcome.")
    else:
        st.info("The scenario does not change the selected outcome.")

    compare = __import__("pandas").DataFrame({
        "state": ["Baseline", "Scenario"],
        "value": [delta["baseline_total"], delta["scenario_total"]],
    })
    st.plotly_chart(
        bar_chart(compare, "state", "value", f"{metric.replace('_', ' ').title()} — scenario impact"),
        width="stretch",
    )
