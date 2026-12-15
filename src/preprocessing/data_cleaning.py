"""Prepare UCI Online Retail data while preserving the raw workbook.

Run from the project root with::

    python -m src.preprocessing.data_cleaning

The module writes new CSV datasets and a JSON quality report to
``data/processed/``. Existing outputs with those names are never overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}

GENERAL_OUTPUT_NAME = "cleaned_retail.csv"
CUSTOMER_OUTPUT_NAME = "customer_analysis.csv"
REPORT_OUTPUT_NAME = "data_cleaning_report.json"


def load_raw_data(file_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load the original Excel workbook without writing to it."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Raw Excel workbook was not found: {path}")

    try:
        return pd.read_excel(path)
    except ImportError as exc:
        raise RuntimeError(
            "An Excel reader is required. Install the project requirements, "
            "including openpyxl."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Could not read the workbook at {path}: {exc}") from exc


def validate_input_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and key types, returning a safe working copy.

    InvoiceDate is parsed on the copy so date strings are accepted. Invalid
    non-missing dates, nonnumeric measures/IDs, and fractional customer IDs
    raise clear errors instead of being silently coerced or discarded.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("The input dataset is empty")

    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Input is missing required columns: " + ", ".join(missing_columns)
        )

    for column in ("Quantity", "UnitPrice", "CustomerID"):
        if not is_numeric_dtype(data[column]):
            raise TypeError(f"Column {column!r} must have a numeric data type")

    working = data.copy()

    # Permit missing CustomerID values, but require all present IDs to be whole.
    customer_ids = working["CustomerID"].dropna()
    if customer_ids.isin([float("inf"), float("-inf")]).any():
        raise ValueError("CustomerID contains infinite values")
    if (customer_ids % 1 != 0).any():
        raise ValueError("CustomerID contains non-integer values")

    original_dates = working["InvoiceDate"]
    parsed_dates = pd.to_datetime(original_dates, errors="coerce")
    invalid_dates = original_dates.notna() & parsed_dates.isna()
    if invalid_dates.any():
        raise ValueError(
            f"InvoiceDate contains {int(invalid_dates.sum()):,} invalid "
            "non-missing value(s)"
        )
    working["InvoiceDate"] = parsed_dates
    return working


def profile_data_quality(data: pd.DataFrame) -> dict[str, Any]:
    """Count missing values, exact duplicates, cancellations, and price/quantity issues."""
    invoice_text = data["InvoiceNo"].astype("string")
    cancellation_mask = invoice_text.str.startswith("C", na=False)

    quantity = data["Quantity"]
    price = data["UnitPrice"]
    return {
        "missing_values_by_column": {
            str(column): int(count)
            for column, count in data.isna().sum().items()
        },
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "cancelled_invoice_rows": int(cancellation_mask.sum()),
        "quantity": {
            "missing": int(quantity.isna().sum()),
            "zero": int((quantity == 0).sum()),
            "negative": int((quantity < 0).sum()),
        },
        "unit_price": {
            "missing": int(price.isna().sum()),
            "zero": int((price == 0).sum()),
            "negative": int((price < 0).sum()),
        },
    }


def clean_retail_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create general and customer-analysis datasets plus a cleaning audit.

    Documented rules, applied in order:
      1. Remove invoices whose invoice number starts with ``C``.
      2. Remove exact duplicate rows.
      3. Keep only rows with positive Quantity and UnitPrice.
      4. Add line-level Revenue and convert present CustomerID values to Int64.
      5. Build a customer-analysis subset with known CustomerID values.

    Valid rows with a missing CustomerID remain in the general dataset.
    The input DataFrame is never modified.
    """
    working = validate_input_data(data)
    quality = profile_data_quality(working)
    row_counts: dict[str, int] = {"input": len(working)}

    # Cancellation detection mirrors the notebook's leading-C invoice rule.
    not_cancelled = ~working["InvoiceNo"].astype("string").str.startswith(
        "C", na=False
    )
    cleaned = working.loc[not_cancelled].copy()
    row_counts["after_cancellation_removal"] = len(cleaned)

    cleaned = cleaned.drop_duplicates().copy()
    row_counts["after_exact_duplicate_removal"] = len(cleaned)

    positive_quantity = cleaned["Quantity"] > 0
    cleaned = cleaned.loc[positive_quantity].copy()
    row_counts["after_nonpositive_quantity_removal"] = len(cleaned)

    positive_price = cleaned["UnitPrice"] > 0
    cleaned = cleaned.loc[positive_price].copy()
    row_counts["after_nonpositive_unit_price_removal"] = len(cleaned)

    # Nullable integer preserves missing IDs while avoiding float-style IDs.
    try:
        cleaned["CustomerID"] = cleaned["CustomerID"].astype("Int64")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not convert CustomerID to nullable integers: {exc}") from exc

    # Revenue is derived on the cleaned copy; the source workbook is untouched.
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    row_counts["general_cleaned"] = len(cleaned)

    customer_data = cleaned.loc[cleaned["CustomerID"].notna()].copy()
    row_counts["customer_analysis"] = len(customer_data)

    latest_date = cleaned["InvoiceDate"].max()
    if pd.isna(latest_date):
        raise ValueError(
            "No valid InvoiceDate remains after cleaning; reference date cannot be calculated"
        )
    reference_date = latest_date + pd.Timedelta(days=1)

    report = {
        "input_rows": row_counts["input"],
        "row_counts": row_counts,
        "quality_before_cleaning": quality,
        "cleaning_rules": [
            "Remove rows whose InvoiceNo starts with 'C'.",
            "Remove exact duplicate rows across all columns.",
            "Remove rows where Quantity is zero, negative, or missing.",
            "Remove rows where UnitPrice is zero, negative, or missing.",
            "Retain missing CustomerID values in the general cleaned dataset.",
            "Exclude missing CustomerID values from customer_analysis.",
            "Add Revenue = Quantity * UnitPrice.",
            "Convert present CustomerID values to pandas nullable Int64.",
        ],
        "reference_date": reference_date.isoformat(),
    }
    return cleaned, customer_data, report


def save_processed_outputs(
    cleaned_data: pd.DataFrame,
    customer_data: pd.DataFrame,
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Save separate CSV datasets and a JSON report without overwriting files."""
    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned_data": destination / GENERAL_OUTPUT_NAME,
        "customer_analysis_data": destination / CUSTOMER_OUTPUT_NAME,
        "report": destination / REPORT_OUTPUT_NAME,
    }

    conflicts = [path for path in paths.values() if path.exists()]
    if conflicts:
        names = ", ".join(str(path) for path in conflicts)
        raise FileExistsError(
            "Refusing to overwrite existing processed output(s): " + names
        )

    try:
        cleaned_data.to_csv(paths["cleaned_data"], index=False)
        customer_data.to_csv(paths["customer_analysis_data"], index=False)
        paths["report"].write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        raise RuntimeError(f"Could not save processed outputs: {exc}") from exc

    return paths


def run_data_cleaning(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run validation, cleaning, auditing, and separate processed-file saves."""
    raw_data = load_raw_data(input_path)
    cleaned_data, customer_data, report = clean_retail_data(raw_data)
    output_paths = save_processed_outputs(
        cleaned_data, customer_data, report, output_dir
    )
    return {
        "cleaned_data": cleaned_data,
        "customer_analysis_data": customer_data,
        "report": report,
        "output_paths": output_paths,
    }


def main() -> int:
    """Command-line entry point for preparing the raw workbook."""
    parser = argparse.ArgumentParser(
        description="Clean Online Retail data and save separate processed outputs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Raw Excel path (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Processed output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    try:
        result = run_data_cleaning(args.input, args.output_dir)
    except (FileNotFoundError, FileExistsError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    print("Data cleaning completed.")
    print("Rows after each step:")
    for step, count in result["report"]["row_counts"].items():
        print(f"  {step}: {count:,}")
    print("\nQuality findings before cleaning:")
    print(json.dumps(result["report"]["quality_before_cleaning"], indent=2))
    print(f"\nReference date: {result['report']['reference_date']}")
    print("\nSaved outputs:")
    for kind, path in result["output_paths"].items():
        print(f"  {kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
