"""Item-based collaborative filtering for the Online Retail dataset.

This module follows notebook cells 14–18. It contains no dashboard or plotting
code and does not write to the input dataset.

Run from the project root with::

    python -m src.recommendation.collaborative_filtering
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "customer_analysis.csv"
)
REQUIRED_COLUMNS = {"CustomerID", "StockCode", "Quantity", "Description"}
MODEL_NEIGHBORS = 6


def load_customer_transactions(
    file_path: str | Path = DEFAULT_INPUT_PATH,
) -> pd.DataFrame:
    """Load customer transactions and validate fields required for recommendations."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Customer-analysis dataset was not found: {path}")

    try:
        # Keep product codes as strings so mixed numeric/alphanumeric codes remain stable.
        data = pd.read_csv(path, dtype={"StockCode": "string"})
    except Exception as exc:
        raise RuntimeError(f"Could not read customer dataset at {path}: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Customer-analysis dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Customer-analysis dataset is empty")
    if data["CustomerID"].isna().any():
        raise ValueError("Customer-analysis dataset contains missing CustomerID values")
    if data["StockCode"].isna().any():
        raise ValueError("Customer-analysis dataset contains missing StockCode values")
    if not pd.api.types.is_numeric_dtype(data["Quantity"]):
        raise TypeError("Quantity must contain numeric values")

    return data


def build_interaction_matrices(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create binary customer-product and transposed product-customer matrices.

    Quantity is first summed by customer and product, as in the notebook. The
    resulting interaction is then set to 1 to represent a purchase.
    """
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cannot build interaction matrices; missing columns: "
            + ", ".join(missing_columns)
        )
    if not pd.api.types.is_numeric_dtype(data["Quantity"]):
        raise TypeError("Quantity must contain numeric values")
    if data["CustomerID"].isna().any() or data["StockCode"].isna().any():
        raise ValueError("CustomerID and StockCode cannot be missing")

    # Aggregate quantities, then use a binary signal rather than purchase volume.
    purchase_data = (
        data.groupby(["CustomerID", "StockCode"], observed=True)["Quantity"]
        .sum()
        .rename("Quantity")
        .reset_index()
    )
    purchase_data["Purchased"] = 1

    customer_product = purchase_data.pivot(
        index="CustomerID",
        columns="StockCode",
        values="Purchased",
    ).fillna(0)
    customer_product.columns.name = "StockCode"

    # Products are observations and customers are the features for item similarity.
    product_customer = customer_product.T
    return customer_product, product_customer


def prepare_normalized_product_vectors(
    product_customer: pd.DataFrame,
) -> tuple[np.ndarray, dict[Any, int]]:
    """Normalize product vectors for cosine similarity using NumPy.

    Each row in ``product_customer`` represents one product and each column a
    customer. Unit-normalizing rows makes their dot product equal cosine
    similarity. The returned mapping preserves each product's row position.
    """
    if not isinstance(product_customer, pd.DataFrame) or product_customer.empty:
        raise ValueError("product_customer must be a non-empty pandas DataFrame")
    if len(product_customer) < MODEL_NEIGHBORS:
        raise ValueError(
            f"At least {MODEL_NEIGHBORS} products are needed to match the notebook's "
            "six-neighbor recommendation behavior"
        )

    try:
        vectors = product_customer.to_numpy(dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Product-customer matrix must contain numeric values: {exc}") from exc
    if not np.isfinite(vectors).all():
        raise ValueError("Product-customer matrix contains non-finite values")

    # Cosine similarity is the dot product after normalizing each product row.
    row_norms = np.linalg.norm(vectors, axis=1)
    normalized_vectors = np.divide(
        vectors,
        row_norms[:, np.newaxis],
        out=np.zeros_like(vectors),
        where=row_norms[:, np.newaxis] != 0,
    )
    product_positions = {
        product_code: position
        for position, product_code in enumerate(product_customer.index)
    }
    return normalized_vectors, product_positions


def build_product_name_map(data: pd.DataFrame) -> pd.Series:
    """Map each product code to its most common non-missing description."""
    missing_columns = sorted({"StockCode", "Description"}.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cannot map product descriptions; missing columns: "
            + ", ".join(missing_columns)
        )

    def most_common_description(values: pd.Series) -> str:
        modes = values.dropna().mode()
        if modes.empty:
            return "Unknown"
        return str(modes.iloc[0])

    names = data.groupby("StockCode", observed=True)["Description"].agg(
        most_common_description
    )
    return names


def recommend_products(
    customer_id: Any,
    customer_product: pd.DataFrame,
    product_customer: pd.DataFrame,
    normalized_product_vectors: np.ndarray,
    product_positions: dict[Any, int],
    product_names: pd.Series,
    top_n: int = 5,
) -> pd.DataFrame:
    """Recommend unseen products using summed cosine similarities.

    For every purchased item, NumPy computes cosine similarity to all product
    vectors. The six highest-similarity items (including the source item, as in
    ``kneighbors``) are considered. Similarities are summed across purchased
    items, already-purchased products are excluded, and the highest scoring
    ``top_n`` products are returned with their most common descriptions.
    """
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")
    if customer_id not in customer_product.index:
        raise ValueError(f"Customer ID {customer_id!r} was not found in the dataset")
    if customer_product.empty or product_customer.empty:
        raise ValueError("Recommendation matrices cannot be empty")
    if normalized_product_vectors.shape != (
        len(product_customer),
        len(customer_product),
    ):
        raise ValueError("Normalized product vectors do not match the input matrices")

    purchased = customer_product.loc[customer_id]
    purchased_products = set(purchased[purchased > 0].index)
    scores: dict[Any, float] = {}

    for product in purchased_products:
        source_position = product_positions.get(product)
        if source_position is None:
            continue
        # For unit vectors, dot products are cosine similarities; clipping only
        # corrects floating-point roundoff outside the mathematical [-1, 1] range.
        similarities = normalized_product_vectors @ normalized_product_vectors[
            source_position
        ]
        similarities = np.clip(similarities, -1.0, 1.0)
        nearest_positions = np.argsort(-similarities, kind="stable")[:MODEL_NEIGHBORS]

        for position in nearest_positions:
            recommended_product = product_customer.index[position]
            if recommended_product in purchased_products:
                continue
            similarity = float(similarities[position])
            scores[recommended_product] = scores.get(recommended_product, 0.0) + similarity

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
    recommendations = pd.DataFrame(
        ranked,
        columns=["StockCode", "RecommendationScore"],
    )
    if recommendations.empty:
        recommendations["ProductName"] = pd.Series(dtype="string")
    else:
        recommendations["ProductName"] = (
            recommendations["StockCode"].map(product_names).fillna("Unknown")
        )
    return recommendations


def run_recommendation_demo(
    file_path: str | Path = DEFAULT_INPUT_PATH,
    customer_id: Any = 12346,
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the model and return recommendations for the selected customer."""
    data = load_customer_transactions(file_path)
    customer_product, product_customer = build_interaction_matrices(data)
    normalized_vectors, product_positions = prepare_normalized_product_vectors(
        product_customer
    )
    product_names = build_product_name_map(data)
    recommendations = recommend_products(
        customer_id,
        customer_product,
        product_customer,
        normalized_vectors,
        product_positions,
        product_names,
        top_n=top_n,
    )
    return customer_product, recommendations


def main() -> int:
    """Demonstrate recommendations for customer 12346, as in the notebook."""
    parser = argparse.ArgumentParser(
        description="Generate item-based product recommendations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--customer-id", default="12346")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    try:
        # CSV customer IDs are numeric; convert CLI text to the matching value type.
        customer_id: Any = int(args.customer_id)
        customer_product, recommendations = run_recommendation_demo(
            args.input,
            customer_id=customer_id,
            top_n=args.top_n,
        )
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    print(f"Customer-product matrix shape: {customer_product.shape}")
    print(f"Customer ID: {customer_id}")
    print("\nRecommended products:")
    if recommendations.empty:
        print("No eligible recommendations were found for this customer.")
    else:
        print(recommendations.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
