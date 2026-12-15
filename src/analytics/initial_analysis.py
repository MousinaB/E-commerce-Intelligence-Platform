"""Initial, read-only analysis for the UCI Online Retail workbook.

Run from the project root with::

    python -m src.analytics.initial_analysis

The workbook is only read. This module does not clean data or write output files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype


# Resolve the default input relative to this module, not the caller's directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"

BUSINESS_METRIC_COLUMNS = (
    "InvoiceNo",
    "StockCode",
    "CustomerID",
    "Country",
    "Quantity",
    "UnitPrice",
)


def load_retail_data(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the Excel workbook into a DataFrame without changing the source.

    Args:
        file_path: Workbook path. Defaults to ``data/raw/Online Retail.xlsx``.

    Raises:
        FileNotFoundError: If the specified workbook does not exist.
        RuntimeError: If the workbook cannot be read as an Excel file.
    """
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Retail workbook was not found: {path}")

    try:
        return pd.read_excel(path)
    except ImportError as exc:
        raise RuntimeError(
            "Reading Excel requires an Excel engine. Install the project's "
            "requirements, including openpyxl."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Could not read Excel workbook at {path}: {exc}") from exc


def inspect_dataset(
    data: pd.DataFrame, preview_rows: int = 5
) -> dict[str, Any]:
    """Collect the notebook's initial structure and data-quality overview.

    This reports the data as loaded; it does not clean or transform it.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if preview_rows < 0:
        raise ValueError("preview_rows must be zero or greater")

    return {
        "shape": data.shape,
        "columns": list(data.columns),
        "data_types": data.dtypes.astype(str),
        "missing_values": data.isna().sum(),
        "duplicate_rows": int(data.duplicated().sum()),
        "preview": data.head(preview_rows),
        # Match the notebook's descriptive summary across all column types.
        "summary_statistics": data.describe(include="all"),
    }


def calculate_business_metrics(data: pd.DataFrame) -> dict[str, int | float]:
    """Calculate the basic business metrics from the original notebook.

    Revenue is calculated for the metric only; no column is added to ``data``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    missing_columns = [
        column for column in BUSINESS_METRIC_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Cannot calculate business metrics; required columns are missing: "
            + ", ".join(missing_columns)
        )

    for column in ("Quantity", "UnitPrice"):
        if not is_numeric_dtype(data[column]):
            raise TypeError(
                f"Cannot calculate revenue: column {column!r} must be numeric."
            )

    try:
        total_revenue = (data["Quantity"] * data["UnitPrice"]).sum()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not calculate total revenue: {exc}") from exc

    return {
        "total_transactions": int(data["InvoiceNo"].nunique()),
        "unique_products": int(data["StockCode"].nunique()),
        "unique_customers": int(data["CustomerID"].nunique()),
        "countries": int(data["Country"].nunique()),
        "total_quantity_sold": int(data["Quantity"].sum()),
        "total_revenue": float(total_revenue),
    }


def print_analysis_report(
    inspection: dict[str, Any], metrics: dict[str, int | float]
) -> None:
    """Print inspection details and business metrics in a readable format."""
    print("INITIAL DATA INSPECTION")
    print(f"Rows: {inspection['shape'][0]:,}")
    print(f"Columns: {inspection['shape'][1]:,}")
    print("\nColumn names:")
    print(inspection["columns"])
    print("\nData types:")
    print(inspection["data_types"].to_string())
    print("\nMissing values:")
    print(inspection["missing_values"].to_string())
    print(f"\nDuplicate rows: {inspection['duplicate_rows']:,}")
    print("\nFirst rows:")
    print(inspection["preview"].to_string(index=False))
    print("\nSummary statistics:")
    print(inspection["summary_statistics"].to_string())

    print("\nBASIC BUSINESS METRICS")
    metric_labels = {
        "total_transactions": "Total transactions",
        "unique_products": "Unique products",
        "unique_customers": "Unique customers",
        "countries": "Countries",
        "total_quantity_sold": "Total quantity sold",
        "total_revenue": "Total revenue",
    }
    for key, label in metric_labels.items():
        value = metrics[key]
        if key == "total_revenue":
            print(f"{label}: {value:,.2f}")
        else:
            print(f"{label}: {value:,}")


def run_initial_analysis(
    file_path: str | Path = DEFAULT_DATA_PATH,
) -> tuple[dict[str, Any], dict[str, int | float]]:
    """Load the workbook and return its inspection and business metrics."""
    data = load_retail_data(file_path)
    inspection = inspect_dataset(data)
    metrics = calculate_business_metrics(data)
    return inspection, metrics


def main() -> int:
    """Command-line entry point for the initial analysis."""
    parser = argparse.ArgumentParser(
        description="Inspect the raw Online Retail workbook without changing it."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to the Excel workbook (default: {DEFAULT_DATA_PATH})",
    )
    args = parser.parse_args()

    try:
        inspection, metrics = run_initial_analysis(args.input)
        print_analysis_report(inspection, metrics)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
