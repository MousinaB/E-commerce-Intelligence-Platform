"""Temporary smoke checks for the chatbot data engine.

Run from the project root with:

    python tests/test_chatbot_data_engine.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot.data_engine import (  # noqa: E402
    format_currency,
    format_number,
    get_customer_rfm_details,
    get_customer_segment_counts,
    get_purchase_prediction_details,
    get_revenue_by_country,
    get_top_customers_by_monetary,
    get_top_selling_products,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)


def display_currency(value: object) -> str:
    """Use an ASCII currency label so output is readable in any terminal."""
    return format_currency(value).replace("£", "GBP ")


def main() -> int:
    """Run each data-engine check and print readable results."""
    try:
        print("1. Total revenue")
        total_revenue = get_total_revenue()
        assert math.isfinite(total_revenue) and total_revenue >= 0
        print(f"   PASS - {display_currency(total_revenue)}")

        print("\n2. Total orders")
        total_orders = get_total_orders()
        assert total_orders > 0
        print(f"   PASS - {format_number(total_orders)} orders")

        print("\n3. Unique customers")
        unique_customers = get_unique_customers()
        assert unique_customers > 0
        print(f"   PASS - {format_number(unique_customers)} customers")

        print("\n4. Top 5 selling products")
        products = get_top_selling_products(top_n=5)
        assert len(products) == 5
        assert {"StockCode", "Description", "QuantitySold", "Revenue"}.issubset(
            products.columns
        )
        product_display = products.copy()
        product_display["QuantitySold"] = product_display["QuantitySold"].map(
            format_number
        )
        product_display["Revenue"] = product_display["Revenue"].map(display_currency)
        print("   PASS")
        print(product_display.to_string(index=False))

        print("\n5. Top 5 customers by monetary value")
        customers = get_top_customers_by_monetary(top_n=5)
        assert len(customers) == 5
        assert {"CustomerID", "Monetary", "Segment"}.issubset(customers.columns)
        customer_display = customers.copy()
        customer_display["Monetary"] = customer_display["Monetary"].map(
            display_currency
        )
        print("   PASS")
        print(customer_display.to_string(index=False))

        print("\n6. Revenue by country")
        country_revenue = get_revenue_by_country()
        assert not country_revenue.empty
        assert {"Country", "Revenue"}.issubset(country_revenue.columns)
        country_display = country_revenue.head(10).copy()
        country_display["Revenue"] = country_display["Revenue"].map(display_currency)
        print(f"   PASS - {len(country_revenue)} countries; top 10:")
        print(country_display.to_string(index=False))

        print("\n7. Customer segment counts")
        segment_counts = get_customer_segment_counts()
        assert not segment_counts.empty
        assert {"Segment", "CustomerCount"}.issubset(segment_counts.columns)
        print("   PASS")
        print(segment_counts.to_string(index=False))

        print("\n8. RFM details for CustomerID 12347")
        rfm_details = get_customer_rfm_details(12347)
        assert rfm_details is not None
        assert str(rfm_details["CustomerID"]).split(".")[0] == "12347"
        print("   PASS")
        for key, value in rfm_details.items():
            print(f"   {key}: {str(value).replace('£', 'GBP ')}")

        print("\n9. Purchase prediction details for CustomerID 611")
        prediction_details = get_purchase_prediction_details(611)
        assert prediction_details is not None
        assert prediction_details["IsLivePrediction"] is False
        assert prediction_details["PredictionBasis"] == "Saved holdout/test-set output"
        print("   PASS")
        for key, value in prediction_details.items():
            print(f"   {key}: {str(value).replace('£', 'GBP ')}")

    except Exception as exc:
        print(f"\nFAILED — {type(exc).__name__}: {exc}")
        return 1

    print("\nAll chatbot data-engine checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
