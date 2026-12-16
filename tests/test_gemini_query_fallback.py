"""Mocked tests for Gemini's classification-only query fallback."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import query_handler  # noqa: E402


class GeminiQueryFallbackTests(unittest.TestCase):
    """Ensure Gemini classifies unfamiliar wording but never supplies results."""

    def _with_classification(self, intent: str, decision: str = "supported"):
        client_patch = patch(
            "src.chatbot.query_handler.llm_client.initialize_gemini_client",
            return_value=Mock(name="gemini_client"),
        )
        client_patch.start()
        self.addCleanup(client_patch.stop)
        response_patch = patch(
            "src.chatbot.query_handler.llm_client.generate_text",
            return_value=json.dumps({"decision": decision, "intent": intent}),
        )
        response_mock = response_patch.start()
        self.addCleanup(response_patch.stop)
        return response_mock

    def test_natural_language_revenue_variation_uses_existing_data_engine(self) -> None:
        response_mock = self._with_classification("total_revenue")
        with patch(
            "src.chatbot.query_handler.data_engine.get_total_revenue",
            return_value=125.5,
        ) as get_revenue:
            response = query_handler.handle_question("How much did the shop bring in?")

        self.assertEqual(response["intent"], "total_revenue")
        self.assertEqual(response["data"]["value"], 125.5)
        get_revenue.assert_called_once_with()
        response_mock.assert_called_once()
        self.assertIn("Question:", response_mock.call_args.args[1])

    def test_singular_product_variation_requests_one_result(self) -> None:
        self._with_classification("top_selling_products")
        products = pd.DataFrame(
            columns=["StockCode", "Description", "QuantitySold", "Revenue"]
        )
        with patch(
            "src.chatbot.query_handler.data_engine.get_top_selling_products",
            return_value=products,
        ) as get_products:
            response = query_handler.handle_question("Which SKU leads in volume?")
        self.assertEqual(response["intent"], "top_selling_products")
        get_products.assert_called_once_with(top_n=1)

    def test_customer_rfm_variation_uses_original_customer_id(self) -> None:
        self._with_classification("customer_rfm_details")
        details = {
            "CustomerID": 12347,
            "RecencyDays": 4,
            "Frequency": 3,
            "Monetary": 125.0,
            "MonetaryFormatted": "£125.00",
            "RFMScore": 9,
            "Segment": "Loyal Customers",
        }
        with patch(
            "src.chatbot.query_handler.data_engine.get_customer_rfm_details",
            return_value=details,
        ) as get_rfm:
            response = query_handler.handle_question(
                "How recently did CustomerID 12347 shop?"
            )
        self.assertEqual(response["intent"], "customer_rfm_details")
        get_rfm.assert_called_once_with(12347)

    def test_purchase_prediction_variation_uses_saved_prediction_data(self) -> None:
        self._with_classification("purchase_prediction_details")
        details = {
            "CustomerID": 611,
            "PredictedCategory": "Likely to Purchase",
            "PurchaseProbabilityFormatted": "82%",
            "ActualPurchaseStatus": "Purchased",
            "PredictionBasis": "Saved holdout/test-set output",
            "IsLivePrediction": False,
            "Notice": "Saved holdout/test-set result; not live.",
        }
        with patch(
            "src.chatbot.query_handler.data_engine.get_purchase_prediction_details",
            return_value=details,
        ) as get_prediction:
            response = query_handler.handle_question("Will customer 611 buy again?")
        self.assertEqual(response["intent"], "purchase_prediction_details")
        self.assertIn("not a live prediction", response["answer"])
        get_prediction.assert_called_once_with(611)

    def test_product_customer_country_and_segment_variations_use_data_engine(self) -> None:
        cases = (
            ("Which merchandise moves fastest?", "top_selling_products"),
            ("Which buyers contribute the largest value?", "top_customers"),
            ("Which markets bring in revenue?", "revenue_by_country"),
            ("Group shoppers by their loyalty tier.", "customer_segment_counts"),
        )
        classifier_replies = [
            json.dumps({"decision": "supported", "intent": intent})
            for _, intent in cases
        ]
        empty_products = pd.DataFrame(
            columns=["StockCode", "Description", "QuantitySold", "Revenue"]
        )
        empty_customers = pd.DataFrame(
            columns=["CustomerID", "Monetary", "Segment"]
        )
        empty_countries = pd.DataFrame(columns=["Country", "Revenue"])
        empty_segments = pd.DataFrame(columns=["Segment", "CustomerCount"])
        with (
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client",
                return_value=Mock(),
            ),
            patch(
                "src.chatbot.query_handler.llm_client.generate_text",
                side_effect=classifier_replies,
            ),
            patch(
                "src.chatbot.query_handler.data_engine.get_top_selling_products",
                return_value=empty_products,
            ) as get_products,
            patch(
                "src.chatbot.query_handler.data_engine.get_top_customers_by_monetary",
                return_value=empty_customers,
            ) as get_customers,
            patch(
                "src.chatbot.query_handler.data_engine.get_revenue_by_country",
                return_value=empty_countries,
            ) as get_country,
            patch(
                "src.chatbot.query_handler.data_engine.get_customer_segment_counts",
                return_value=empty_segments,
            ) as get_segments,
        ):
            results = [query_handler.handle_question(question) for question, _ in cases]

        self.assertEqual(
            [result["intent"] for result in results],
            [intent for _, intent in cases],
        )
        get_products.assert_called_once_with(top_n=5)
        get_customers.assert_called_once_with(top_n=5)
        get_country.assert_called_once_with()
        get_segments.assert_called_once_with()

    def test_ambiguous_customer_question_preserves_id_and_asks_clarification(self) -> None:
        self._with_classification("", decision="ambiguous")
        response = query_handler.handle_question(
            "What is the history for customer 12347?"
        )
        self.assertEqual(response["intent"], "clarification")
        self.assertFalse(response["success"])
        self.assertEqual(response["data"], {"CustomerID": 12347})

    def test_unsupported_question_keeps_rule_based_fallback(self) -> None:
        self._with_classification("", decision="unsupported")
        response = query_handler.handle_question("Can you explain our retail strategy?")
        self.assertEqual(response["intent"], "unsupported")
        self.assertFalse(response["success"])
        self.assertIn("Could you rephrase", response["answer"])

    def test_obvious_weather_question_is_rejected_without_gemini(self) -> None:
        with (
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client"
            ) as init,
            patch("src.chatbot.query_handler.llm_client.generate_text") as generate,
        ):
            response = query_handler.handle_question("What is the weather today?")
        self.assertEqual(response["intent"], "out_of_scope")
        self.assertFalse(response["success"])
        self.assertIn("e-commerce", response["answer"])
        init.assert_not_called()
        generate.assert_not_called()

    def test_api_failure_returns_friendly_rule_based_fallback(self) -> None:
        with (
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client",
                return_value=Mock(),
            ),
            patch(
                "src.chatbot.query_handler.llm_client.generate_text",
                side_effect=RuntimeError("private API diagnostic"),
            ),
        ):
            response = query_handler.handle_question("How much did the shop bring in?")
        self.assertEqual(response["intent"], "unsupported")
        self.assertFalse(response["success"])
        self.assertNotIn("private API diagnostic", response["answer"])
        self.assertNotIn("private API diagnostic", response["message"])

    def test_api_timeout_returns_friendly_rule_based_fallback(self) -> None:
        with (
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client",
                return_value=Mock(),
            ),
            patch(
                "src.chatbot.query_handler.llm_client.generate_text",
                side_effect=TimeoutError("private timeout details"),
            ),
        ):
            response = query_handler.handle_question("How much did the shop bring in?")
        self.assertEqual(response["intent"], "unsupported")
        self.assertFalse(response["success"])
        self.assertIn("revenue", response["message"].lower())
        self.assertNotIn("private timeout details", repr(response))

    def test_existing_rule_match_skips_gemini(self) -> None:
        with (
            patch(
                "src.chatbot.query_handler.data_engine.get_total_orders",
                return_value=8,
            ),
            patch("src.chatbot.query_handler.llm_client.initialize_gemini_client") as init,
        ):
            response = query_handler.handle_question("How many orders?")
        self.assertEqual(response["intent"], "total_orders")
        init.assert_not_called()

    def test_gemini_output_cannot_inject_business_results(self) -> None:
        response_mock = self._with_classification("total_orders")
        response_mock.return_value = json.dumps(
            {"decision": "supported", "intent": "total_orders", "answer": "999"}
        )
        with patch(
            "src.chatbot.query_handler.data_engine.get_total_orders",
            return_value=8,
        ) as get_orders:
            response = query_handler.handle_question("Count all checkout transactions")
        self.assertEqual(response["data"]["value"], 8)
        self.assertNotIn("999", response["answer"])
        get_orders.assert_called_once_with()


if __name__ == "__main__":
    unittest.main(verbosity=2)
