from __future__ import annotations

import html
from typing import Any

import streamlit as st


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --dl-primary: #2563eb;
            --dl-bg: #f7f8fb;
            --dl-card: #ffffff;
            --dl-text: #111827;
            --dl-muted: #667085;
            --dl-border: #e5e7eb;
            --dl-success: #16a34a;
            --dl-warning: #d97706;
            --dl-danger: #dc2626;
        }
        .stApp { background: var(--dl-bg); }
        [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--dl-border); }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
        .block-container { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
        h1, h2, h3 { color: var(--dl-text); letter-spacing: -0.02em; }
        .dl-hero {
            background: linear-gradient(135deg, #ffffff 0%, #eef4ff 100%);
            border: 1px solid #dbe5f5; border-radius: 20px;
            padding: 1.5rem 1.7rem; margin-bottom: 1.25rem;
        }
        .dl-card {
            background: var(--dl-card); border: 1px solid var(--dl-border);
            border-radius: 16px; padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 2px rgba(16,24,40,.04);
            height: 100%;
        }
        .dl-label { color: var(--dl-muted); font-size: .78rem; text-transform: uppercase;
            letter-spacing: .08em; font-weight: 700; }
        .dl-value { color: var(--dl-text); font-size: 1.55rem; font-weight: 750; margin-top: .25rem; }
        .dl-sub { color: var(--dl-muted); font-size: .86rem; margin-top: .25rem; }
        .dl-insight { border-left: 4px solid var(--dl-primary); background: #fff;
            border-radius: 12px; padding: .9rem 1rem; margin: .55rem 0; border-top: 1px solid var(--dl-border);
            border-right: 1px solid var(--dl-border); border-bottom: 1px solid var(--dl-border); }
        .dl-answer { background: #fff; border: 1px solid var(--dl-border); border-radius: 18px;
            padding: 1.25rem 1.4rem; box-shadow: 0 2px 8px rgba(16,24,40,.05); }
        .dl-kicker { color: var(--dl-primary); font-weight: 750; font-size: .8rem; text-transform: uppercase;
            letter-spacing: .08em; }
        .dl-muted { color: var(--dl-muted); }
        .dl-chip { display: inline-block; background: #eff6ff; color: #1d4ed8; padding: .25rem .55rem;
            border-radius: 999px; font-size: .75rem; font-weight: 700; margin: .15rem .2rem .15rem 0; }
        div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--dl-border);
            padding: .8rem 1rem; border-radius: 14px; }
        button[kind="primary"] { border-radius: 10px; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    inject_styles()
    icon_text = f"{html.escape(icon)} " if icon else ""
    st.markdown(
        f"""
        <div class="dl-hero">
          <div class="dl-kicker">DataLens AI</div>
          <h1 style="margin:.25rem 0 .35rem">{icon_text}{html.escape(title)}</h1>
          <div class="dl-muted">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, value: Any, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="dl-card">
          <div class="dl-label">{html.escape(str(title))}</div>
          <div class="dl-value">{html.escape(str(value))}</div>
          <div class="dl-sub">{html.escape(str(subtitle))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dataset_context(df=None) -> None:
    if df is None:
        return
    name = st.session_state.get("datalens_dataset_name", "Current dataset")
    file_type = st.session_state.get("datalens_file_type", "")
    raw = st.session_state.get("datalens_raw_df")
    raw_rows = len(raw) if raw is not None else len(df)
    clean_rows = len(df)
    st.caption(
        f"Active file: **{name}** · {file_type.upper() or 'DATA'} · "
        f"{raw_rows:,} source rows · {clean_rows:,} analytical rows · {len(df.columns):,} columns"
    )
