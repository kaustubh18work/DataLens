#!/usr/bin/env bash
set -euo pipefail
python scripts/smoke_test.py
streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=8501
