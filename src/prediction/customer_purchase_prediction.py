"""Prepare customer features and a future-purchase target for Section 5.

This module implements only the data-preparation portion of the notebook's
customer purchase prediction workflow. It does not train a model, create charts,
or write any files.

Run from the project root with::

    python -m src.prediction.customer_purchase_prediction
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_retail.csv"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "customer_purchase_features.csv"
)
CUTOFF_DATE = pd.Timestamp("2011-09-01")
TARGET_END = pd.Timestamp("2011-11-30 23:59:59")

REQUIRED_COLUMNS = {
    "CustomerID",
    "InvoiceNo",
    "InvoiceDate",
    "Revenue",
    "Quantity",
    "StockCode",
}
FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "CustomerTenure",
    "AvgOrderValue",
]
TARGET_COLUMN = "PurchasedNext90Days"


def load_cleaned_data(file_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load and validate the processed transaction CSV without changing it."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned transaction dataset was not found: {path}")

    try:
        # Identifiers remain text labels; this does not alter source CSV contents.
        data = pd.read_csv(path, dtype={"InvoiceNo": "string", "StockCode": "string"})
    except Exception as exc:
        raise RuntimeError(f"Could not read cleaned dataset at {path}: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cleaned dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Cleaned transaction dataset is empty")

    for column in ("Quantity", "Revenue", "CustomerID"):
        if not is_numeric_dtype(data[column]):
            raise TypeError(f"Column {column!r} must contain numeric values")

    original_dates = data["InvoiceDate"]
    parsed_dates = pd.to_datetime(original_dates, errors="coerce")
    invalid_dates = original_dates.notna() & parsed_dates.isna()
    if invalid_dates.any():
        raise ValueError(
            f"InvoiceDate contains {int(invalid_dates.sum()):,} invalid value(s)"
        )
    if parsed_dates.isna().any():
        raise ValueError("InvoiceDate contains missing values")
    data["InvoiceDate"] = parsed_dates

    customer_ids = data["CustomerID"].dropna()
    if (customer_ids % 1 != 0).any():
        raise ValueError("CustomerID contains non-integer values")
    return data


def split_historical_and_future(
    data: pd.DataFrame,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
    target_end: pd.Timestamp = TARGET_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the notebook's historical and future transaction datasets.

    Rows with missing CustomerID are excluded from in-memory copies only. The
    source DataFrame and CSV remain unchanged.
    """
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cannot split transactions; missing columns: "
            + ", ".join(missing_columns)
        )

    cutoff = pd.Timestamp(cutoff_date)
    end = pd.Timestamp(target_end)
    if end < cutoff:
        raise ValueError("target_end must be on or after cutoff_date")

    # Match the notebook's earlier known-customer cleaning without saving changes.
    eligible = data.loc[data["CustomerID"].notna()].copy()
    eligible["CustomerID"] = eligible["CustomerID"].astype(int)

    history = eligible.loc[eligible["InvoiceDate"] < cutoff].copy()
    future = eligible.loc[
        (eligible["InvoiceDate"] >= cutoff)
        & (eligible["InvoiceDate"] <= end)
    ].copy()
    return history, future


def build_customer_features(
    history: pd.DataFrame,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
) -> pd.DataFrame:
    """Calculate the seven customer features from historical transactions."""
    needed = {
        "CustomerID",
        "InvoiceNo",
        "InvoiceDate",
        "Revenue",
        "Quantity",
        "StockCode",
    }
    missing_columns = sorted(needed.difference(history.columns))
    if missing_columns:
        raise ValueError(
            "Cannot build customer features; missing columns: "
            + ", ".join(missing_columns)
        )
    if history.empty:
        raise ValueError("Historical transaction set is empty")

    cutoff = pd.Timestamp(cutoff_date)
    # Retain the notebook's exact aggregation definitions and order-value method.
    features = history.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda dates: (cutoff - dates.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        FirstPurchase=("InvoiceDate", "min"),
    )

    features["CustomerTenure"] = (cutoff - features["FirstPurchase"]).dt.days

    # Average order value is the mean of each customer's invoice-level totals.
    order_values = (
        history.groupby(["CustomerID", "InvoiceNo"])["Revenue"]
        .sum()
        .groupby("CustomerID")
        .mean()
    )
    features["AvgOrderValue"] = order_values
    features = features.drop(columns="FirstPurchase")
    return features[FEATURE_COLUMNS]


def add_future_purchase_target(
    features: pd.DataFrame,
    future: pd.DataFrame,
) -> pd.DataFrame:
    """Add the notebook's binary PurchasedNext90Days customer target."""
    if "CustomerID" not in future.columns:
        raise ValueError("Future transactions must contain CustomerID")
    if features.empty:
        raise ValueError("Customer feature table is empty")

    future_customers = future["CustomerID"].dropna().unique()
    labeled_features = features.copy()
    labeled_features[TARGET_COLUMN] = (
        labeled_features.index.isin(future_customers)
    ).astype(int)
    return labeled_features


def prepare_prediction_data(
    file_path: str | Path = DEFAULT_INPUT_PATH,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
    target_end: pd.Timestamp = TARGET_END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load transactions, split periods, and return customer features and target."""
    data = load_cleaned_data(file_path)
    history, future = split_historical_and_future(data, cutoff_date, target_end)
    features = build_customer_features(history, cutoff_date)
    labeled_features = add_future_purchase_target(features, future)
    return history, future, labeled_features


def print_preparation_summary(
    history: pd.DataFrame,
    future: pd.DataFrame,
    features: pd.DataFrame,
) -> None:
    """Print dataset shapes, feature names, target distribution, and sample rows."""
    print(f"Historical records: {history.shape}")
    print(f"Future records: {future.shape}")
    print(f"Customer feature dataset shape: {features.shape}")
    print("\nFeature columns:")
    print([column for column in features.columns if column != TARGET_COLUMN])
    print(f"\n{TARGET_COLUMN} distribution:")
    print(features[TARGET_COLUMN].value_counts().sort_index().to_string())
    print("\nSample customer rows:")
    print(features.head().to_string())


def save_customer_features(
    features: pd.DataFrame,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Save the labeled customer feature table to a separate CSV file."""
    if features.empty:
        raise ValueError("Cannot save an empty customer feature dataset")

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Keep CustomerID as the index column, matching the notebook's export.
        features.to_csv(path, index=True, index_label="CustomerID")
    except Exception as exc:
        raise RuntimeError(f"Could not save customer features to {path}: {exc}") from exc
    return path


def main() -> int:
    """Run Section 5 data preparation, save features, and print the summary."""
    parser = argparse.ArgumentParser(
        description="Prepare customer features and future-purchase labels."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    try:
        history, future, features = prepare_prediction_data(args.input)
        print_preparation_summary(history, future, features)
        output_path = save_customer_features(features, args.output)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")
    print(f"\nCustomer feature dataset saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
