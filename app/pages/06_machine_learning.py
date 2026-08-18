import streamlit as st
import pandas as pd

from app.components.ui import page_header, dataset_context

page_header(
    "Machine Learning Lab",
    "A guided, production-oriented workspace for selecting targets, training validated model suites, evaluating performance and exporting the best model.",
    "🤖",
)

df = st.session_state.get("datalens_cleaned_df")
if df is None:
    st.info("Upload and create an analytical dataset first.")
    st.stop()

dataset_context(df)

from src.ml.dataset_profiler import profile_for_ml
from src.ml.leakage import detect_target_leakage

profile = profile_for_ml(df)
groups = profile.columns_by_type
identifiers = set(groups.get("identifier", []))

st.subheader("Dataset intelligence")
type_order = [
    ("numeric", "Numeric"), ("metric", "Business metric"), ("categorical", "Categorical"),
    ("binary", "Binary / Boolean"), ("boolean", "Boolean"), ("datetime", "Date / time"),
    ("identifier", "Identifier"), ("text", "Text"), ("high_cardinality_text", "High-cardinality text"),
    ("geographic", "Geographic"), ("percentage", "Percentage"), ("unknown", "Other / Unknown"),
]
cols = st.columns(4)
shown = 0
for key, label in type_order:
    count = profile.counts.get(key, 0)
    if count:
        cols[shown % 4].metric(label, count)
        shown += 1

with st.expander("View detected fields"):
    for key, label in type_order:
        values = groups.get(key, [])
        if values:
            st.markdown(f"**{label}:** " + ", ".join(f"`{x}`" for x in values))

st.subheader("Recommended ML tasks")
if profile.recommended_tasks:
    task_cols = st.columns(min(3, len(profile.recommended_tasks)))
    for i, task in enumerate(profile.recommended_tasks):
        with task_cols[i % len(task_cols)]:
            target = task.get("target")
            target_text = f"Suggested target: **{target}**" if target else "No target required"
            st.markdown(
                f"""<div class="dl-card">
                <div class="dl-kicker">{task['confidence']} confidence</div>
                <h4 style="margin:.35rem 0">{task['task']}</h4>
                <div class="dl-muted">{task['reason']}</div>
                <div style="margin-top:.7rem">{target_text}</div>
                </div>""",
                unsafe_allow_html=True,
            )
else:
    st.info("No suitable machine-learning task was detected from the current fields.")

problem = st.selectbox(
    "Choose an ML workflow",
    ["Classification", "Regression", "Forecasting", "Clustering", "Anomaly Detection", "Text Analytics"],
)


def _save_results(results, task: str, best) -> None:
    st.session_state["datalens_last_ml_results"] = results
    st.session_state["datalens_last_ml_task"] = task
    st.session_state["datalens_last_ml_best"] = best


if problem == "Classification":
    from sklearn.model_selection import train_test_split
    from src.ml.classification import train_classification_models
    from src.ml.model_selection import choose_best_classification

    targets = list(dict.fromkeys(
        c for c in groups.get("categorical", []) + groups.get("binary", []) + groups.get("boolean", []) + groups.get("geographic", [])
        if c not in identifiers and df[c].notna().sum() >= 10
    ))
    if not targets:
        st.warning("No suitable categorical or binary target was detected.")
    else:
        target = st.selectbox("Prediction target", targets)
        class_count = int(df[target].nunique(dropna=True))
        st.caption(f"{class_count} observed classes · {df[target].notna().sum():,} non-missing target values")
        if class_count > 20:
            st.warning("This field has many unique classes and may be unsuitable for classification.")
        if st.button("Train classification model suite", type="primary"):
            X = df.drop(columns=[target])
            y = df[target]
            valid = y.notna()
            X, y = X.loc[valid].copy(), y.loc[valid].copy()
            if len(y) < 10:
                st.error("At least 10 usable observations are required for a meaningful train/test evaluation.")
            elif y.nunique() < 2:
                st.error("The target must contain at least two classes.")
            elif y.value_counts().min() < 2:
                st.error("Each class needs at least two observations for validation.")
            else:
                leakage = detect_target_leakage(X, y, target)
                if leakage:
                    st.warning("Potential target leakage detected. Review these fields before treating very high model scores as generalizable.")
                    st.dataframe(pd.DataFrame(leakage), width="stretch", hide_index=True)
                try:
                    test_size = 0.2
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
                    results = train_classification_models(X_train, X_test, y_train, y_test)
                    best = choose_best_classification(results)
                    _save_results(results, "Classification", best)
                    table = pd.DataFrame([{"Model": r.model_name, **r.holdout_metrics, **r.cv_metrics} for r in results])
                    st.dataframe(table, width="stretch", hide_index=True)
                    chart_data = table.set_index("Model")[["f1"]].sort_values("f1", ascending=False)
                    st.bar_chart(chart_data, y_label="Weighted F1")
                    st.success(f"Best model: **{best.model_name}** · CV F1: **{best.cv_metrics['cv_f1_mean']:.3f}**")
                    st.session_state["datalens_last_ml_target"] = target
                    st.session_state["datalens_last_ml_features"] = list(X.columns)
                except ValueError as exc:
                    st.error(str(exc))

elif problem == "Regression":
    from sklearn.model_selection import train_test_split
    from src.ml.regression import train_regression_models
    from src.ml.model_selection import choose_best_regression

    targets = list(dict.fromkeys(
        c for c in groups.get("metric", []) + groups.get("numeric", []) + groups.get("percentage", [])
        if c not in identifiers and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 10
    ))
    if not targets:
        st.warning("No suitable numeric prediction target was detected.")
    else:
        target = st.selectbox("Prediction target", targets)
        y_preview = pd.to_numeric(df[target], errors="coerce")
        st.caption(f"{y_preview.notna().sum():,} usable target values · {y_preview.nunique(dropna=True):,} distinct values")
        if st.button("Train regression model suite", type="primary"):
            X = df.drop(columns=[target])
            y = y_preview
            valid = y.notna()
            X, y = X.loc[valid].copy(), y.loc[valid].copy()
            if len(y) < 10:
                st.error("At least 10 usable observations are required for a meaningful train/test evaluation.")
            elif y.nunique() < 2:
                st.error("The regression target must contain at least two distinct values.")
            else:
                leakage = detect_target_leakage(X, y, target)
                if leakage:
                    st.warning("Potential target leakage detected. Review these fields before treating very high model scores as generalizable.")
                    st.dataframe(pd.DataFrame(leakage), width="stretch", hide_index=True)
                try:
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    results = train_regression_models(X_train, X_test, y_train, y_test)
                    best = choose_best_regression(results)
                    _save_results(results, "Regression", best)
                    table = pd.DataFrame([{"Model": r.model_name, **r.holdout_metrics, **r.cv_metrics} for r in results])
                    st.dataframe(table, width="stretch", hide_index=True)
                    chart_data = table.set_index("Model")[["mae"]].sort_values("mae", ascending=True)
                    st.bar_chart(chart_data, y_label="Holdout MAE")
                    st.success(f"Best model: **{best.model_name}** · CV MAE: **{best.cv_metrics['cv_mae_mean']:.3f}**")
                    st.session_state["datalens_last_ml_target"] = target
                    st.session_state["datalens_last_ml_features"] = list(X.columns)
                except ValueError as exc:
                    st.error(str(exc))

elif problem == "Forecasting":
    from src.ml.forecasting import exponential_smoothing_forecast
    from src.visualization.charts import forecast_chart

    dates = groups.get("datetime", [])
    metrics = groups.get("metric", []) + groups.get("numeric", []) + groups.get("percentage", [])
    if not dates or not metrics:
        st.warning("Forecasting requires at least one date/time field and one numeric business measure.")
    else:
        c1, c2, c3 = st.columns(3)
        date = c1.selectbox("Time field", dates)
        metric = c2.selectbox("Measure", metrics)
        periods = c3.slider("Future periods (months)", 1, 24, 6)
        if st.button("Build forecast", type="primary"):
            try:
                result = exponential_smoothing_forecast(df, date, metric, periods)
                st.plotly_chart(forecast_chart(result["historical"], result["forecast"], date, metric), width="stretch")
                st.dataframe(result["forecast"], width="stretch", hide_index=True)
                st.info("Forecast values are estimates based on historical patterns and should be reviewed against business context before decisions are made.")
            except ValueError as exc:
                st.error(str(exc))

elif problem == "Clustering":
    from src.ml.clustering import kmeans_clustering
    features = [c for c in groups.get("metric", []) + groups.get("numeric", []) + groups.get("percentage", []) if c not in identifiers]
    if not features:
        st.warning("Clustering needs numeric behavioral features.")
    else:
        selected = st.multiselect("Behavioral features", features, default=features[:min(3, len(features))])
        k = st.slider("Number of segments", 2, min(10, max(2, len(df) - 1)), 3)
        if st.button("Create segments", type="primary"):
            if len(df) < k:
                st.error("The dataset must contain more rows than the requested number of segments.")
            elif not selected:
                st.error("Select at least one numeric feature.")
            else:
                try:
                    result = kmeans_clustering(df, selected, k)
                    output = df.copy()
                    output["segment"] = result.labels
                    c1, c2 = st.columns(2)
                    c1.metric("Segments", k)
                    silhouette = result.metrics.get("silhouette")
                    c2.metric("Silhouette score", "Not available" if silhouette is None else f"{silhouette:.3f}")
                    st.dataframe(output.head(100), width="stretch", hide_index=True)
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))

elif problem == "Anomaly Detection":
    from src.analytics.advanced_anomalies import isolation_forest_anomalies
    features = [c for c in groups.get("metric", []) + groups.get("numeric", []) + groups.get("percentage", []) if c not in identifiers]
    if not features:
        st.warning("Anomaly detection needs numeric measures.")
    else:
        selected = st.multiselect("Measures to monitor", features, default=features[:min(3, len(features))])
        if st.button("Detect unusual records", type="primary"):
            if not selected:
                st.error("Select at least one measure.")
            else:
                try:
                    result = isolation_forest_anomalies(df, selected)
                    flagged = result[result["isolation_anomaly"]]
                    c1, c2 = st.columns(2)
                    c1.metric("Unusual records", f"{len(flagged):,}")
                    c2.metric("Share of dataset", f"{len(flagged) / max(len(df), 1):.1%}")
                    st.dataframe(flagged.head(100), width="stretch", hide_index=True)
                except ValueError as exc:
                    st.error(str(exc))

else:
    from sklearn.feature_extraction.text import TfidfVectorizer
    text_columns = groups.get("text", []) + groups.get("high_cardinality_text", [])
    if not text_columns:
        st.warning("No text fields were detected.")
    else:
        text_col = st.selectbox("Text field", text_columns)
        if st.button("Analyze text", type="primary"):
            text = df[text_col].fillna("").astype(str)
            if text.str.strip().eq("").all():
                st.error("The selected text field contains no usable text.")
            else:
                vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
                try:
                    matrix = vectorizer.fit_transform(text)
                    scores = matrix.mean(axis=0).A1
                    terms = vectorizer.get_feature_names_out()
                    top = pd.DataFrame({"Term": terms, "Importance": scores}).sort_values("Importance", ascending=False).head(20)
                    st.dataframe(top, width="stretch", hide_index=True)
                except ValueError as exc:
                    st.error(f"Text analysis could not be completed: {exc}")

# Model export is deliberately separated from training so users can review metrics before downloading.
last_best = st.session_state.get("datalens_last_ml_best")
if last_best is not None:
    st.divider()
    st.subheader("Model export")
    st.caption("The exported bundle contains the complete preprocessing + model pipeline and evaluation metadata.")
    from src.ml.export import export_model_bundle, validate_model_bundle
    bundle = export_model_bundle(
        last_best.pipeline,
        last_best.model_name,
        st.session_state.get("datalens_last_ml_task", problem),
        {**last_best.holdout_metrics, **last_best.cv_metrics},
        st.session_state.get("datalens_last_ml_features", []),
        target_classes=getattr(last_best, "target_classes", None),
    )
    # Validate before presenting the download button.
    validate_model_bundle(bundle)
    target_name = st.session_state.get("datalens_last_ml_target", "target")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in target_name)
    st.download_button(
        "Download production model bundle",
        bundle,
        file_name=f"datalens_{st.session_state.get('datalens_last_ml_task', problem).lower().replace(' ', '_')}_{safe_name}_model.zip",
        mime="application/zip",
        type="primary",
    )
