from __future__ import annotations

import importlib


def test_streamlit_app_package_imports():
    module = importlib.import_module("app.components.ui")

    assert hasattr(module, "page_header")
    assert hasattr(module, "dataset_context")
