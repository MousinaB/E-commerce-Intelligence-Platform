"""Unit tests for greeting, help, and rule-based chatbot intent routing.

Run from the project root with::

    python tests/test_chatbot_query_handler.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot.query_handler import handle_question  # noqa: E402


RESPONSE_KEYS = {"intent", "answer", "data", "success", "message"}


class QueryHandlerTests(unittest.TestCase):
    """Cover common question variants without reading project datasets."""

    def assert_response_shape(self, response: dict) -> None:
        self.assertEqual(set(response), RESPONSE_KEYS)

    def test_greetings_are_friendly_and_punctuation_insensitive(self) -> None:
        for greeting in (
            "hi",
            "HELLO!",
            "Hey...",
            "Good morning!",
            "good afternoon.",
        ):
            with self.subTest(greeting=greeting):
                response = handle_question(greeting)
                self.assert_response_shape(response)
                self.assertTrue(response["success"])
                self.assertEqual(response["intent"], "greeting")
                self.assertIn("Hello!", response["answer"])
                self.assertIn("sales", response["answer"].lower())

    def test_help_variants_return_categories_examples_and_type_count(self) -> None:
        for question in (
            "What can you do?",
            "What questions can I ask?",
            "How many types of questions can you answer?",
        ):
            with self.subTest(question=question):
                response = handle_question(question)
                self.assert_response_shape(response)
                self.assertTrue(response["success"])
                self.assertEqual(response["intent"], "help")
                self.assertEqual(response["data"]["question_types"], 9)
                self.assertGreaterEqual(len(response["data"]["categories"]), 4)
                self.assertIn("CustomerID 12347", response["answer"])

    @patch("src.chatbot.query_handler.data_engine.get_total_revenue", return_value=1250.5)
    def test_revenue_variations(self, get_revenue) -> None:
        for question in ("What's the total sales?", "HOW MUCH REVENUE?"):
            with self.subTest(question=question):
                response = handle_question(question)
                self.assert_response_shape(response)
                self.assertEqual(response["intent"], "total_revenue")
                self.assertEqual(response["data"]["value"], 1250.5)
        self.assertEqual(get_revenue.call_count, 2)

    @patch("src.chatbot.query_handler.data_engine.get_total_orders", return_value=42)
    def test_order_count_variations(self, get_orders) -> None:
        for question in ("How many orders?", "What's the total number of orders?"):
            response = handle_question(question)
            self.assert_response_shape(response)
            self.assertEqual(response["intent"], "total_orders")
            self.assertEqual(response["data"]["value"], 42)
        self.assertEqual(get_orders.call_count, 2)

    @patch("src.chatbot.query_handler.data_engine.get_unique_customers", return_value=17)
    def test_customer_count_variations(self, get_customers) -> None:
        for question in ("How many unique customers?", "Number of customers."):
            response = handle_question(question)
            self.assert_response_shape(response)
            self.assertEqual(response["intent"], "unique_customers")
            self.assertEqual(response["data"]["value"], 17)
        self.assertEqual(get_customers.call_count, 2)

    @patch("src.chatbot.query_handler.data_engine.get_top_selling_products")
    def test_top_product_variations_and_requested_count(self, get_products) -> None:
        get_products.return_value = pd.DataFrame(
            [
                {
                    "StockCode": "A1",
                    "Description": "Widget",
                    "QuantitySold": 9,
                    "Revenue": 90.0,
                }
            ]
        )
        response = handle_question("Show me the top 3 selling products!")
        self.assert_response_shape(response)
        self.assertEqual(response["intent"], "top_selling_products")
        get_products.assert_called_once_with(top_n=3)

        get_products.reset_mock()
        handle_question("Which products sold the most?")
        get_products.assert_called_once_with(top_n=5)

    @patch("src.chatbot.query_handler.data_engine.get_top_selling_products")
    def test_singular_best_selling_product_questions_return_only_one(self, get_products) -> None:
        get_products.return_value = pd.DataFrame(
            [
                {
                    "StockCode": "A1",
                    "Description": "Widget",
                    "QuantitySold": 9,
                    "Revenue": 90.0,
                }
            ]
        )
        questions = (
            "Which product sells the most?",
            "What is our best-selling product?",
            "What is the most popular product?",
            "Which product has the highest sales?",
            "Show me the number one product.",
        )
        for question in questions:
            with self.subTest(question=question):
                get_products.reset_mock()
                response = handle_question(question)
                self.assert_response_shape(response)
                self.assertEqual(response["intent"], "top_selling_products")
                self.assertEqual(len(response["data"]), 1)
                self.assertIn("Top-selling product: Widget", response["answer"])
                get_products.assert_called_once_with(top_n=1)

    def test_customer_lookup_without_detail_type_clarifies_and_preserves_id(self) -> None:
        with patch(
            "src.chatbot.query_handler.llm_client.initialize_gemini_client"
        ) as init_gemini:
            response = handle_question("Tell me about customer 12347")
        self.assert_response_shape(response)
        self.assertEqual(response["intent"], "customer_details")
        self.assertFalse(response["success"])
        self.assertIn("RFM details", response["answer"])
        self.assertIn("purchase prediction", response["answer"])
        self.assertEqual(response["data"], {"CustomerID": 12347})
        init_gemini.assert_not_called()

    @patch("src.chatbot.query_handler.data_engine.get_top_customers_by_monetary")
    def test_top_customer_variations_and_requested_count(self, get_customers) -> None:
        get_customers.return_value = pd.DataFrame(
            [{"CustomerID": 12347, "Monetary": 90.0, "Segment": "Champions"}]
        )
        response = handle_question("Who are the top 2 customers?")
        self.assert_response_shape(response)
        self.assertEqual(response["intent"], "top_customers")
        get_customers.assert_called_once_with(top_n=2)

        get_customers.reset_mock()
        handle_question("Which customer spent the most?")
        get_customers.assert_called_once_with(top_n=5)

    @patch("src.chatbot.query_handler.data_engine.get_revenue_by_country")
    def test_revenue_by_country_variations(self, get_country_revenue) -> None:
        get_country_revenue.return_value = pd.DataFrame(
            [{"Country": "France", "Revenue": 100.0}]
        )
        for question in ("Revenue by country", "Show sales per country."):
            response = handle_question(question)
            self.assert_response_shape(response)
            self.assertEqual(response["intent"], "revenue_by_country")
        self.assertEqual(get_country_revenue.call_count, 2)

    @patch("src.chatbot.query_handler.data_engine.get_revenue_by_country")
    def test_highest_country_revenue_variations_return_top_country(
        self, get_country_revenue
    ) -> None:
        get_country_revenue.return_value = pd.DataFrame(
            [{"Country": "United Kingdom", "Revenue": 9001744.09}]
        )
        questions = (
            "Which country contributes the highest revenue?",
            "Which country generates the most revenue?",
            "What is our top revenue-generating country?",
            "Show me the country with maximum sales.",
        )
        for question in questions:
            with self.subTest(question=question):
                response = handle_question(question)
                self.assert_response_shape(response)
                self.assertEqual(response["intent"], "revenue_by_country")
                self.assertEqual(len(response["data"]), 1)
                self.assertEqual(response["data"][0]["Country"], "United Kingdom")
                self.assertIn("£9,001,744.09", response["answer"])
        self.assertEqual(get_country_revenue.call_count, len(questions))
        self.assertTrue(
            all(call.kwargs == {"top_n": 1} for call in get_country_revenue.call_args_list)
        )

    @patch("src.chatbot.query_handler.data_engine.get_customer_segment_counts")
    def test_segment_count_variations(self, get_segment_counts) -> None:
        get_segment_counts.return_value = pd.DataFrame(
            [{"Segment": "Champions", "CustomerCount": 10}]
        )
        for question in (
            "Customer segment counts",
            "How many Champions?",
            "Segment breakdown!",
        ):
            response = handle_question(question)
            self.assert_response_shape(response)
            self.assertEqual(response["intent"], "customer_segment_counts")
        self.assertEqual(get_segment_counts.call_count, 3)

    @patch("src.chatbot.query_handler.data_engine.get_customer_rfm_details")
    def test_customer_rfm_details(self, get_rfm) -> None:
        get_rfm.return_value = {
            "CustomerID": 12347,
            "RecencyDays": 2,
            "Frequency": 7,
            "Monetary": 4310.0,
            "MonetaryFormatted": "£4,310.00",
            "RFMScore": 12,
            "Segment": "Champions",
        }
        response = handle_question("What segment is customer ID #12347 in?")
        self.assert_response_shape(response)
        self.assertEqual(response["intent"], "customer_rfm_details")
        get_rfm.assert_called_once_with(12347)

    @patch("src.chatbot.query_handler.data_engine.get_purchase_prediction_details")
    def test_saved_purchase_prediction_is_not_live(self, get_prediction) -> None:
        get_prediction.return_value = {
            "CustomerID": 611,
            "PredictedCategory": "Likely to Purchase",
            "PurchaseProbabilityFormatted": "99.4%",
            "ActualPurchaseStatus": "Purchased",
            "PredictionBasis": "Saved holdout/test-set output",
            "IsLivePrediction": False,
            "Notice": "Saved holdout/test-set result; not live.",
        }
        response = handle_question("Show the saved prediction for CustomerID 611.")
        self.assert_response_shape(response)
        self.assertEqual(response["intent"], "purchase_prediction_details")
        self.assertIn("not a live prediction", response["answer"])
        get_prediction.assert_called_once_with(611)

    def test_unsupported_and_unrelated_words_do_not_trigger_intents(self) -> None:
        with patch("src.chatbot.query_handler._interpret_question_with_gemini", return_value=None):
            for question in (
                "The salesperson went to a higher segment of the market.",
                "Can you predict tomorrow's weather?",
            ):
                with self.subTest(question=question):
                    response = handle_question(question)
                    self.assert_response_shape(response)
                    self.assertFalse(response["success"])
                    self.assertEqual(response["intent"], "unsupported")
                    self.assertTrue(response["message"])

    def test_customer_specific_questions_require_a_valid_customer_id(self) -> None:
        missing_id = handle_question("Show RFM details.")
        invalid_id = handle_question("Show RFM details for CustomerID abc.")
        self.assertFalse(missing_id["success"])
        self.assertIn("CustomerID", missing_id["answer"])
        self.assertFalse(invalid_id["success"])
        self.assertIn("invalid", invalid_id["answer"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
