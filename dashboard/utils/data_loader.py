"""Cached loaders for processed project datasets and quality reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

CSV_DATASETS = {
    "cleaned_retail": "cleaned_retail.csv",
    "customer_analysis": "customer_analysis.csv",
    "customer_rfm_segments": "customer_rfm_segments.csv",
    "customer_purchase_features": "customer_purchase_features.csv",
    "customer_purchase_predictions": "customer_purchase_predictions.csv",
}
JSON_REPORTS = {
    "data_cleaning_report": "data_cleaning_report.json",
}


@st.cache_data(show_spinner=False)
def load_csv(dataset_name: str) -> pd.DataFrame:
    """Load a known processed CSV, displaying a clear message on failure.

    Args:
        dataset_name: Key from ``CSV_DATASETS`` (for example,
            ``"cleaned_retail"`` or ``"customer_rfm_segments"``).
    """
    filename = CSV_DATASETS.get(dataset_name)
    if filename is None:
        st.error(
            f"Unknown processed dataset '{dataset_name}'. Available datasets: "
            + ", ".join(sorted(CSV_DATASETS))
        )
        return pd.DataFrame()

    path = PROCESSED_DATA_DIR / filename
    if not path.is_file():
        st.error(
            f"Required dataset is missing: `{path.relative_to(PROJECT_ROOT)}`. "
            "Run the relevant data-preparation step before opening this dashboard page."
        )
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(
            f"Could not read `{path.relative_to(PROJECT_ROOT)}`: {exc}"
        )
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_json_report(report_name: str) -> dict[str, Any]:
    """Load a known processed JSON report with a clear Streamlit error on failure."""
    filename = JSON_REPORTS.get(report_name)
    if filename is None:
        st.error(
            f"Unknown processed report '{report_name}'. Available reports: "
            + ", ".join(sorted(JSON_REPORTS))
        )
        return {}

    path = PROCESSED_DATA_DIR / filename
    if not path.is_file():
        st.error(
            f"Required report is missing: `{path.relative_to(PROJECT_ROOT)}`. "
            "Run the data-cleaning step before opening this dashboard page."
        )
        return {}

    try:
        with path.open("r", encoding="utf-8") as report_file:
            report = json.load(report_file)
    except (OSError, json.JSONDecodeError) as exc:
        st.error(
            f"Could not read `{path.relative_to(PROJECT_ROOT)}`: {exc}"
        )
        return {}

    if not isinstance(report, dict):
        st.error(
            f"Expected `{path.relative_to(PROJECT_ROOT)}` to contain a JSON object."
        )
        return {}
    return report
