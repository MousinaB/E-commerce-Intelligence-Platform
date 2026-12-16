"""Read-only data access and query helpers for the project chatbot.

This module uses only Pandas and the Python standard library. It does not
depend on Streamlit, load a model, or make requests to external services.
Run imports from the project root, for example::

    from src.chatbot.data_engine import get_total_revenue, format_currency
    print(format_currency(get_total_revenue()))
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DATASET_FILES = {
    "cleaned_retail": "cleaned_retail.csv",
    "customer_rfm_segments": "customer_rfm_segments.csv",
    "customer_purchase_predictions": "customer_purchase_predictions.csv",
    "customer_purchase_features": "customer_purchase_features.csv",
}

REQUIRED_COLUMNS = {
    "cleaned_retail": {
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "CustomerID",
        "Country",
        "Revenue",
    },
    "customer_rfm_segments": {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "RFM_Score",
        "Segment",
    },
    "customer_purchase_predictions": {
        "CustomerID",
        "Purchase_Probability",
        "Predicted_Purchase",
        "Customer_Category",
    },
    "customer_purchase_features": {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "CustomerTenure",
        "AvgOrderValue",
        "PurchasedNext90Days",
    },
}

NUMERIC_COLUMNS = {
    "cleaned_retail": {"Quantity", "UnitPrice", "CustomerID", "Revenue"},
    "customer_rfm_segments": {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "R_Score",
        "F_Score",
        "M_Score",
        "RFM_Score",
    },
    "customer_purchase_predictions": {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "CustomerTenure",
        "AvgOrderValue",
        "Actual_Purchase",
        "Purchase_Probability",
        "Predicted_Purchase",
    },
    "customer_purchase_features": {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "CustomerTenure",
        "AvgOrderValue",
        "PurchasedNext90Days",
    },
}

SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At Risk",
    "Lost Customers",
]

PREDICTION_NOTICE = (
    "This is a saved holdout/test-set prediction, not a live prediction."
)


def _validate_dataset(data: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Validate a loaded or supplied frame and return a safe in-memory copy."""
    if dataset_name not in REQUIRED_COLUMNS:
        raise ValueError(f"Unknown processed dataset: {dataset_name!r}")
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame")

    missing_columns = sorted(REQUIRED_COLUMNS[dataset_name].difference(data.columns))
    if missing_columns:
        raise ValueError(
            f"{DATASET_FILES[dataset_name]} is missing required columns: "
            + ", ".join(missing_columns)
        )

    # Coerce numeric columns only in a copy; malformed values become missing.
    validated = data.copy()
    for column in NUMERIC_COLUMNS[dataset_name].intersection(validated.columns):
        original_non_missing = validated[column].notna()
        numeric = pd.to_numeric(validated[column], errors="coerce")
        if original_non_missing.any() and numeric.notna().sum() == 0:
            raise TypeError(
                f"{DATASET_FILES[dataset_name]} column {column!r} "
                "does not contain numeric values"
            )
        validated[column] = numeric
    return validated


@lru_cache(maxsize=4)
def _load_processed_dataset_cached(
    dataset_name: str,
    path_text: str,
    modified_ns: int,
    file_size: int,
) -> pd.DataFrame:
    """Cache parsed data by file identity and modification metadata."""
    del modified_ns, file_size  # Included in the cache key for stale-file invalidation.
    path = Path(path_text)
    try:
        dtype_overrides = (
            {"InvoiceNo": "string", "StockCode": "string"}
            if dataset_name == "cleaned_retail"
            else None
        )
        data = pd.read_csv(path, dtype=dtype_overrides, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"Could not read processed dataset {path}: {exc}") from exc
    return _validate_dataset(data, dataset_name)


def load_processed_dataset(dataset_name: str) -> pd.DataFrame:
    """Load and validate one known CSV from ``data/processed/``.

    Args:
        dataset_name: One of the keys in ``DATASET_FILES``.

    Raises:
        ValueError: If the dataset key or required schema is invalid.
        FileNotFoundError: If the requested processed CSV is missing.
        RuntimeError: If Pandas cannot read the CSV.
    """
    filename = DATASET_FILES.get(dataset_name)
    if filename is None:
        raise ValueError(
            f"Unknown dataset {dataset_name!r}; choose from "
            + ", ".join(DATASET_FILES)
        )

    path = PROCESSED_DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Processed dataset was not found: {path}")

    try:
        stat = path.stat()
    except OSError as exc:
        raise RuntimeError(f"Could not inspect processed dataset {path}: {exc}") from exc

    # Return an independent DataFrame so callers cannot mutate the cached copy.
    return _load_processed_dataset_cached(
        dataset_name,
        str(path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
    ).copy(deep=True)


def load_cleaned_retail() -> pd.DataFrame:
    """Load the cleaned transaction dataset used for sales questions."""
    return load_processed_dataset("cleaned_retail")


def load_customer_rfm_segments() -> pd.DataFrame:
    """Load customer RFM metrics and their saved segment labels."""
    return load_processed_dataset("customer_rfm_segments")


def load_customer_purchase_predictions() -> pd.DataFrame:
    """Load saved holdout/test-set customer prediction results."""
    return load_processed_dataset("customer_purchase_predictions")


def load_customer_purchase_features() -> pd.DataFrame:
    """Load prepared historical features and the next-period purchase target."""
    return load_processed_dataset("customer_purchase_features")


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load all four chatbot datasets, validating each schema as it is read."""
    return {name: load_processed_dataset(name) for name in DATASET_FILES}


def _resolve_data(data: pd.DataFrame | None, dataset_name: str) -> pd.DataFrame:
    """Load a dataset when omitted, or validate a caller-supplied DataFrame."""
    if data is None:
        return load_processed_dataset(dataset_name)
    return _validate_dataset(data, dataset_name)


def _numeric_column(data: pd.DataFrame, column: str) -> pd.Series:
    """Return numeric values, treating missing and malformed cells as missing."""
    return pd.to_numeric(data[column], errors="coerce")


def _sum_or_zero(values: pd.Series) -> float:
    """Sum valid numeric values and return zero if every value is missing."""
    total = values.sum(min_count=1)
    return float(total) if pd.notna(total) else 0.0


def _most_common_description(values: pd.Series) -> str:
    """Return the most frequent nonblank description or ``Unknown``."""
    descriptions = values.dropna().astype(str).str.strip()
    descriptions = descriptions.loc[descriptions.ne("")]
    modes = descriptions.mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def _normalize_customer_id(customer_id: Any) -> str | None:
    """Normalize integer-like IDs so ``12345`` matches ``12345.0`` safely."""
    if pd.isna(customer_id):
        return None
    value = str(customer_id).strip()
    if not value:
        return None
    try:
        numeric_id = float(value)
    except ValueError:
        return value
    return str(int(numeric_id)) if numeric_id.is_integer() else value


def _find_customer_row(data: pd.DataFrame, customer_id: Any) -> pd.Series | None:
    """Find one customer row, returning ``None`` when the ID is not present."""
    normalized_id = _normalize_customer_id(customer_id)
    if normalized_id is None:
        raise ValueError("CustomerID must be a non-empty value")

    id_keys = data["CustomerID"].map(_normalize_customer_id)
    matches = data.loc[id_keys == normalized_id]
    if matches.empty:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"CustomerID {customer_id!r} appears more than once in the dataset"
        )
    return matches.iloc[0]


def get_total_revenue(data: pd.DataFrame | None = None) -> float:
    """Return total transaction revenue in GBP from the cleaned dataset."""
    transactions = _resolve_data(data, "cleaned_retail")
    return _sum_or_zero(_numeric_column(transactions, "Revenue"))


def get_total_orders(data: pd.DataFrame | None = None) -> int:
    """Return the number of distinct non-missing invoice numbers."""
    transactions = _resolve_data(data, "cleaned_retail")
    return int(transactions["InvoiceNo"].nunique(dropna=True))


def get_unique_customers(data: pd.DataFrame | None = None) -> int:
    """Return known unique customers, excluding missing CustomerID values."""
    transactions = _resolve_data(data, "cleaned_retail")
    return int(transactions["CustomerID"].nunique(dropna=True))


def get_top_selling_products(
    top_n: int = 10,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return products ranked by quantity sold, with revenue and descriptions.

    The result retains numeric ``QuantitySold`` and ``Revenue`` columns for
    further calculations. Use :func:`format_number` and :func:`format_currency`
    when presenting those values in a chat response.
    """
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")
    transactions = _resolve_data(data, "cleaned_retail")
    work = transactions.assign(
        _Quantity=_numeric_column(transactions, "Quantity"),
        _Revenue=_numeric_column(transactions, "Revenue"),
    )
    products = (
        work.groupby("StockCode", dropna=False)
        .agg(
            Description=("Description", _most_common_description),
            QuantitySold=("_Quantity", lambda values: _sum_or_zero(values)),
            Revenue=("_Revenue", lambda values: _sum_or_zero(values)),
        )
        .reset_index()
    )
    products["StockCode"] = products["StockCode"].astype("string").fillna("Unknown")
    products["QuantitySold"] = pd.to_numeric(
        products["QuantitySold"], errors="coerce"
    ).fillna(0)
    products["Revenue"] = pd.to_numeric(products["Revenue"], errors="coerce").fillna(0)
    return products.sort_values(
        ["QuantitySold", "Revenue"], ascending=[False, False], kind="stable"
    ).head(top_n).reset_index(drop=True)


def get_top_customers_by_monetary(
    top_n: int = 10,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return customers ranked by saved RFM Monetary value."""
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")
    customers = _resolve_data(data, "customer_rfm_segments")
    work = customers.assign(Monetary=_numeric_column(customers, "Monetary"))
    ranked = work.dropna(subset=["CustomerID"]).sort_values(
        "Monetary", ascending=False, na_position="last", kind="stable"
    )
    return ranked[["CustomerID", "Monetary", "Segment"]].head(top_n).reset_index(
        drop=True
    )


def get_revenue_by_country(
    top_n: int | None = None,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return revenue by country, optionally limited to the top ``top_n`` rows."""
    if top_n is not None and top_n <= 0:
        raise ValueError("top_n must be greater than zero when provided")
    transactions = _resolve_data(data, "cleaned_retail")
    work = transactions.assign(Revenue=_numeric_column(transactions, "Revenue"))
    revenue = (
        work.groupby("Country", dropna=False)["Revenue"]
        .agg(lambda values: _sum_or_zero(values))
        .rename("Revenue")
        .reset_index()
    )
    revenue["Country"] = revenue["Country"].astype("string").fillna("Unknown country")
    revenue = revenue.sort_values("Revenue", ascending=False, kind="stable")
    if top_n is not None:
        revenue = revenue.head(top_n)
    return revenue.reset_index(drop=True)


def get_customer_segment_counts(
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return unique customer counts by saved RFM segment."""
    customers = _resolve_data(data, "customer_rfm_segments")
    work = customers.copy()
    work["Segment"] = work["Segment"].fillna("Unknown").astype(str)
    counts = (
        work.groupby("Segment", dropna=False)["CustomerID"]
        .nunique(dropna=True)
        .rename("CustomerCount")
        .reindex(SEGMENT_ORDER, fill_value=0)
    )
    unexpected = sorted(set(work["Segment"]) - set(SEGMENT_ORDER))
    if unexpected:
        additional = work.loc[work["Segment"].isin(unexpected)].groupby("Segment")[
            "CustomerID"
        ].nunique(dropna=True)
        counts = pd.concat([counts, additional.rename("CustomerCount")])
    return counts.rename_axis("Segment").reset_index()


def get_customer_rfm_details(
    customer_id: Any,
    data: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Return saved RFM metrics for one customer, or ``None`` if not found."""
    customers = _resolve_data(data, "customer_rfm_segments")
    row = _find_customer_row(customers, customer_id)
    if row is None:
        return None

    monetary = row.get("Monetary")
    return {
        "CustomerID": row["CustomerID"],
        "RecencyDays": int(row["Recency"]) if pd.notna(row["Recency"]) else None,
        "Frequency": int(row["Frequency"]) if pd.notna(row["Frequency"]) else None,
        "Monetary": float(monetary) if pd.notna(monetary) else None,
        "MonetaryFormatted": format_currency(monetary),
        "RFMScore": int(row["RFM_Score"]) if pd.notna(row["RFM_Score"]) else None,
        "Segment": str(row["Segment"]) if pd.notna(row["Segment"]) else "Unknown",
    }


def get_purchase_prediction_details(
    customer_id: Any,
    data: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Return a saved holdout prediction and clearly mark it as non-live.

    This function only reads the prediction CSV. It does not load the pickle
    model, retrain a model, or generate a new prediction.
    """
    predictions = _resolve_data(data, "customer_purchase_predictions")
    row = _find_customer_row(predictions, customer_id)
    if row is None:
        return None

    probability = row.get("Purchase_Probability")
    predicted_value = row.get("Predicted_Purchase")
    predicted_class = int(predicted_value) if pd.notna(predicted_value) else None
    category = row.get("Customer_Category")
    if pd.isna(category) or not str(category).strip():
        category = {
            1: "Likely to Purchase",
            0: "Less Likely to Purchase",
        }.get(predicted_class, "Unknown")

    actual_value = row.get("Actual_Purchase")
    actual_class = int(actual_value) if pd.notna(actual_value) else None
    actual_status = {
        1: "Purchased",
        0: "Not Purchased",
    }.get(actual_class, "Unavailable")

    details: dict[str, Any] = {
        "CustomerID": row["CustomerID"],
        "PurchaseProbability": (
            float(probability) if pd.notna(probability) else None
        ),
        "PurchaseProbabilityFormatted": format_percentage(probability),
        "PredictedPurchase": predicted_class,
        "PredictedCategory": str(category),
        "ActualPurchase": actual_class,
        "ActualPurchaseStatus": actual_status,
        "PredictionBasis": "Saved holdout/test-set output",
        "IsLivePrediction": False,
        "Notice": PREDICTION_NOTICE,
    }
    if "Monetary" in row.index:
        details["Monetary"] = (
            float(row["Monetary"]) if pd.notna(row["Monetary"]) else None
        )
        details["MonetaryFormatted"] = format_currency(row["Monetary"])
    return details


def format_currency(value: Any, decimals: int = 2) -> str:
    """Format a numeric value as GBP, returning ``N/A`` for missing/invalid data."""
    if decimals < 0:
        raise ValueError("decimals must be zero or greater")
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not pd.notna(amount):
        return "N/A"
    return f"£{amount:,.{decimals}f}"


def format_number(value: Any, decimals: int | None = None) -> str:
    """Format counts or measurements with thousands separators and safe nulls."""
    if decimals is not None and decimals < 0:
        raise ValueError("decimals must be zero or greater")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not pd.notna(number):
        return "N/A"
    if decimals is None:
        return f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return f"{number:,.{decimals}f}"


def format_percentage(value: Any, decimals: int = 1) -> str:
    """Format a probability in the 0–1 range as a percentage."""
    if decimals < 0:
        raise ValueError("decimals must be zero or greater")
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not pd.notna(probability):
        return "N/A"
    return f"{probability:.{decimals}%}"
