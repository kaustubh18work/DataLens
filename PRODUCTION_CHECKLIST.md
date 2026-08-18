# DataLens AI — Production Deployment Checklist

Run these commands from the repository root with the project `.venv` activated.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q app src tests scripts
pytest -q
python scripts/runtime_flow_audit.py
python scripts/smoke_test.py
python scripts/streamlit_runtime_audit.py
python scripts/production_audit.py
```

Then launch the real application:

```bash
python -m streamlit run app/streamlit_app.py
```

## Automated gates

- Python compilation succeeds for application, source, tests and scripts.
- All unit/integration tests pass.
- The deterministic end-to-end flow passes: ingestion → cleaning → analytics → statistics → ML → export → report → AI Analyst.
- All required runtime dependencies import successfully.
- Every Streamlit page executes headlessly against the bundled sample dataset.
- Statistics return stable schemas with statistic, p-value, decision and interpretation fields where applicable.
- Hypothesis testing includes one-sample t-test, Welch two-sample t-test, Mann-Whitney U and one-way ANOVA.
- A/B testing validates counts, uplift, significance and confidence interval and uses Fisher's exact test for sparse 2×2 tables.
- ML recommendation families are unique and semantic typing correctly distinguishes numeric business measures from text/categorical fields.
- Empty targets/features are rejected before training.
- Classification and regression suites train all advertised base models.
- Classification model exports preserve original target labels after reload.
- Model metrics are calculated from the actual holdout predictions and cross-validation results.
- Trend parsing is explicit and month-end aggregation uses `ME`.
- Excel and Power BI exports include deterministic source metrics and metadata.
- No critical runtime traceback is present.

## Manual acceptance flow

1. Upload CSV, Excel, JSON, Parquet and a table-bearing PDF where applicable.
2. Create the analytical dataset.
3. Confirm the main dashboard file information matches source and analytical rows.
4. Open every sidebar page once.
5. Run descriptive statistics.
6. Run a confidence interval.
7. Run a one-sample t-test.
8. Run a two-group Welch t-test.
9. Run a non-parametric two-group test when appropriate.
10. Run ANOVA with three or more groups when appropriate.
11. Run an A/B test and verify rates, uplift, p-value, confidence interval and test method.
12. Run chi-square association when two categorical fields exist.
13. Open ML Lab and verify recommendation cards are unique and data types are correctly classified.
14. Train classification and inspect all model metrics and the comparison chart.
15. Train regression and inspect all model metrics and the comparison chart.
16. Build a forecast and inspect the historical/forecast chart.
17. Run clustering and review silhouette score where available.
18. Run anomaly detection and inspect flagged records.
19. Run text analytics where text exists.
20. Download the production model bundle and reload it; classification predictions must use the original labels.
21. Open Reports and reconcile displayed values with the source data.
22. Download Excel and verify KPI/Data Dictionary/Semantic Types/Quality sheets.
23. Download the Power BI-ready package and verify analytical CSV plus documentation.
24. Open AI Analyst and ask ranking/trend/forecast/anomaly questions; confirm business-readable answers and relevant charts.
25. Confirm no page produces a runtime traceback.

## Accuracy rule

DataLens calculations, metrics and statistical results are deterministic. AI narrative is never the source of truth for numerical values. If evidence is insufficient, the application should say so instead of inventing an answer.

No deployment should proceed if the application produces a runtime traceback during the acceptance flow.
