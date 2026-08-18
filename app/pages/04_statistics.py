import html

import pandas as pd
import streamlit as st

from app.components.ui import page_header, dataset_context

page_header(
    "Statistics Lab",
    "Use descriptive statistics, confidence intervals, hypothesis tests and A/B testing to turn data into evidence-based business decisions.",
    "📐",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.statistics.descriptive import descriptive_statistics
from src.statistics.confidence import mean_confidence_interval
from src.statistics.hypothesis import (
    one_sample_ttest, independent_ttest, mann_whitney_test, one_way_anova, chi_square_test,
)
from src.statistics.ab_testing import two_proportion_ab_test

numeric = list(df.select_dtypes(include="number").columns)
categorical = list(df.select_dtypes(include=["object", "string", "category", "bool"]).columns)


def _render_decision(result: dict, key: str = "significant") -> None:
    interpretation = html.escape(str(result.get("interpretation", "The test completed.")))
    significant = bool(result.get(key, False))
    if significant:
        st.success(interpretation)
    else:
        st.info(interpretation)
    warning = result.get("assumption_warning")
    if warning:
        st.warning(str(warning))


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Descriptive", "Confidence interval", "Hypothesis test", "A/B test", "Association"]
)

with tab1:
    desc = descriptive_statistics(df)
    if desc.empty:
        st.warning("No numeric columns are available.")
    else:
        st.dataframe(desc, width="stretch", hide_index=True)

with tab2:
    if numeric:
        col = st.selectbox("Business measure", numeric, key="ci_metric")
        confidence = st.slider("Confidence level", 0.80, 0.99, 0.95, 0.01, key="ci_confidence")
        if st.button("Calculate interval", type="primary", key="calculate_ci"):
            try:
                result = mean_confidence_interval(df[col], confidence)
                c1, c2, c3 = st.columns(3)
                c1.metric("Sample mean", f"{result['mean']:,.2f}")
                c2.metric("Lower bound", f"{result['lower']:,.2f}")
                c3.metric("Upper bound", f"{result['upper']:,.2f}")
                st.info(
                    f"Based on {result['n']:,} usable observations, the estimated population mean is between "
                    f"{result['lower']:,.2f} and {result['upper']:,.2f} at the {confidence:.0%} confidence level."
                )
            except ValueError as exc:
                st.error(str(exc))
    else:
        st.info("No numeric fields are available for a confidence interval.")

with tab3:
    if not numeric:
        st.info("No numeric fields are available for hypothesis testing.")
    else:
        test_type = st.radio(
            "Test type",
            ["One-sample mean", "Compare two groups", "Non-parametric two groups", "Compare 3+ groups"],
            horizontal=True,
        )
        alpha = st.select_slider(
            "Significance threshold (α)",
            options=[0.01, 0.05, 0.10],
            value=0.05,
            format_func=lambda x: f"{x:.0%}",
        )
        confidence = max(0.80, min(0.99, 1 - alpha))
        if test_type == "One-sample mean":
            col = st.selectbox("Business measure", numeric, key="ttest_metric")
            population_mean = st.number_input("Reference value", value=0.0, key="reference_mean")
            if st.button("Run hypothesis test", type="primary", key="one_sample_test"):
                try:
                    result = one_sample_ttest(df[col], population_mean, alpha=alpha, confidence=confidence)
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Test statistic", f"{result['statistic']:.3f}")
                    c2.metric("p-value", f"{result['p_value']:.4f}")
                    c3.metric("Usable observations", f"{result['n']:,}")
                    c4.metric("Effect size", f"{result['effect_size']:.3f}")
                    st.caption(
                        f"{confidence:.0%} confidence interval for the mean: "
                        f"{result['confidence_interval_lower']:,.2f} to {result['confidence_interval_upper']:,.2f}"
                    )
                    _render_decision(result)
                except ValueError as exc:
                    st.error(str(exc))
        else:
            if len(numeric) < 1 or len(categorical) < 1:
                st.info("A group comparison requires a numeric measure and a categorical grouping field.")
            else:
                metric = st.selectbox("Business measure", numeric, key="ind_metric")
                group_col = st.selectbox("Group field", categorical, key="ind_group")
                groups = [x for x in df[group_col].dropna().unique().tolist()]
                if test_type == "Compare 3+ groups":
                    if len(groups) < 3:
                        st.warning("The selected grouping field needs at least three groups for ANOVA.")
                    elif st.button("Compare groups", type="primary", key="anova_test"):
                        try:
                            selected_groups = groups[:10]
                            result = one_way_anova(
                                [df.loc[df[group_col] == group, metric] for group in selected_groups],
                                alpha=alpha,
                            )
                            c1, c2, c3 = st.columns(3)
                            c1.metric("F statistic", f"{result['statistic']:.3f}")
                            c2.metric("p-value", f"{result['p_value']:.4f}")
                            c3.metric("Groups compared", result["groups"])
                            st.caption("Groups: " + ", ".join(map(str, selected_groups)))
                            _render_decision(result)
                        except ValueError as exc:
                            st.error(str(exc))
                else:
                    if len(groups) < 2:
                        st.warning("The selected grouping field needs at least two groups.")
                    else:
                        a_name = st.selectbox("Group A", groups, index=0, key="group_a")
                        b_options = [x for x in groups if x != a_name]
                        b_name = st.selectbox("Group B", b_options, key="group_b")
                        if st.button("Compare groups", type="primary", key="ind_test"):
                            try:
                                a_values = df.loc[df[group_col] == a_name, metric]
                                b_values = df.loc[df[group_col] == b_name, metric]
                                if test_type == "Non-parametric two groups":
                                    result = mann_whitney_test(a_values, b_values, alpha=alpha)
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric(f"{a_name} median", f"{result['median_a']:,.2f}")
                                    c2.metric(f"{b_name} median", f"{result['median_b']:,.2f}")
                                    c3.metric("p-value", f"{result['p_value']:.4f}")
                                else:
                                    result = independent_ttest(
                                        a_values, b_values, alpha=alpha, confidence=confidence,
                                    )
                                    c1, c2, c3, c4 = st.columns(4)
                                    c1.metric(f"{a_name} mean", f"{result['mean_a']:,.2f}")
                                    c2.metric(f"{b_name} mean", f"{result['mean_b']:,.2f}")
                                    c3.metric("p-value", f"{result['p_value']:.4f}")
                                    c4.metric("Effect size", "N/A" if result['effect_size'] is None else f"{result['effect_size']:.3f}")
                                    st.caption(
                                        f"Difference (A − B): {result['difference']:,.2f} · "
                                        f"{confidence:.0%} CI: {result['confidence_interval_lower']:,.2f} to {result['confidence_interval_upper']:,.2f}"
                                    )
                                _render_decision(result)
                            except ValueError as exc:
                                st.error(str(exc))

with tab4:
    st.caption("Compare conversion or success rates between a Control group and a Treatment group.")
    c1, c2, c3, c4 = st.columns(4)
    control_success = c1.number_input("Control successes", min_value=0, value=50, key="control_success")
    control_trials = c2.number_input("Control trials", min_value=1, value=1000, key="control_trials")
    treatment_success = c3.number_input("Treatment successes", min_value=0, value=60, key="treatment_success")
    treatment_trials = c4.number_input("Treatment trials", min_value=1, value=1000, key="treatment_trials")
    confidence = st.slider("Confidence level", 0.80, 0.99, 0.95, 0.01, key="ab_confidence")
    if st.button("Compare groups", type="primary", key="ab_test"):
        if control_success > control_trials or treatment_success > treatment_trials:
            st.error("Successes cannot exceed trials.")
        else:
            try:
                result = two_proportion_ab_test(
                    int(control_success), int(control_trials),
                    int(treatment_success), int(treatment_trials),
                    confidence=confidence,
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Control rate", f"{result['control_conversion']:.2%}")
                c2.metric("Treatment rate", f"{result['treatment_conversion']:.2%}")
                uplift = result['relative_uplift']
                c3.metric("Relative uplift", "Not defined" if uplift is None else f"{uplift:+.2%}")
                c4.metric("p-value", f"{result['p_value']:.4f}")
                st.metric(
                    f"{confidence:.0%} CI for treatment − control",
                    f"{result['confidence_interval_lower']:+.2%} to {result['confidence_interval_upper']:+.2%}",
                )
                st.bar_chart(
                    pd.DataFrame({
                        "Conversion rate": [result['control_conversion'], result['treatment_conversion']]
                    }, index=["Control", "Treatment"]),
                    y_label="Rate",
                )
                _render_decision(result, key="statistically_significant")
            except ValueError as exc:
                st.error(str(exc))

with tab5:
    st.caption("Test whether two categorical fields are statistically associated.")
    if len(categorical) < 2:
        st.info("At least two categorical fields are required for an association test.")
    else:
        col_a, col_b = st.columns(2)
        a = col_a.selectbox("First categorical field", categorical, key="chi_a")
        b = col_b.selectbox("Second categorical field", [x for x in categorical if x != a], key="chi_b")
        alpha = st.select_slider("Significance threshold (α)", options=[0.01, 0.05, 0.10], value=0.05, format_func=lambda x: f"{x:.0%}", key="chi_alpha")
        if st.button("Run association test", type="primary", key="chi_test"):
            table = pd.crosstab(df[a], df[b])
            try:
                result = chi_square_test(table, alpha=alpha)
                c1, c2, c3 = st.columns(3)
                c1.metric("Chi-square statistic", f"{result['statistic']:.3f}")
                c2.metric("p-value", f"{result['p_value']:.4f}")
                c3.metric("Degrees of freedom", result["degrees_of_freedom"])
                _render_decision(result)
                with st.expander("Observed counts"):
                    st.dataframe(table, width="stretch")
            except ValueError as exc:
                st.error(str(exc))
