import streamlit as st

from src.health.healthcheck import health_report

st.title("🩺 System Health")

report = health_report()

if report["status"] == "ok":
    st.success("DataLens AI core is healthy.")

st.json(report)
