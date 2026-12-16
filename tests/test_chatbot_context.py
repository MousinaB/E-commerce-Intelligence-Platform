"""Tests for deterministic chatbot follow-up context."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.chatbot_ui import (  # noqa: E402
    CHAT_HISTORY_KEY,
    CONVERSATION_CONTEXT_KEY,
    _clear_chat_state,
    _context_after_response,
)
from src.chatbot.query_handler import handle_question  # noqa: E402


class ChatbotContextTests(unittest.TestCase):
    """Check follow-up resolution and Streamlit context lifecycle."""

    def test_country_followups_use_country_data_engine_without_gemini(self) -> None:
        context = {"intent": "revenue_by_country", "country": "United Kingdom"}
        frame = pd.DataFrame(
            [
                {"Country": "United Kingdom", "Revenue": 9001744.09},
                {"Country": "France", "Revenue": 209625.37},
            ]
        )
        questions = (
            "What is its revenue?",
            "How much does it generate?",
            "Show me its sales.",
        )
        with (
            patch(
                "src.chatbot.query_handler.data_engine.get_revenue_by_country",
                return_value=frame,
            ) as get_country_revenue,
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client"
            ) as initialize,
        ):
            responses = [handle_question(question, context=context) for question in questions]

        for response in responses:
            self.assertEqual(response["intent"], "revenue_by_country")
            self.assertIn("United Kingdom", response["answer"])
            self.assertEqual(response["data"][0]["Revenue"], 9001744.09)
        self.assertEqual(get_country_revenue.call_count, len(questions))
        initialize.assert_not_called()

    def test_customer_followup_reuses_only_prior_customer_id(self) -> None:
        details = {
            "CustomerID": 12347,
            "RecencyDays": 4,
            "Frequency": 3,
            "Monetary": 125.0,
            "MonetaryFormatted": "£125.00",
            "RFMScore": 9,
            "Segment": "Loyal Customers",
        }
        with (
            patch(
                "src.chatbot.query_handler.data_engine.get_customer_rfm_details",
                return_value=details,
            ) as get_rfm,
            patch(
                "src.chatbot.query_handler.llm_client.initialize_gemini_client"
            ) as initialize,
        ):
            response = handle_question(
                "What is their segment?",
                context={"intent": "customer_details", "customer_id": 12347},
            )
        self.assertEqual(response["intent"], "customer_rfm_details")
        get_rfm.assert_called_once_with(12347)
        initialize.assert_not_called()

    def test_customer_followup_can_answer_detail_after_clarification(self) -> None:
        prediction = {
            "CustomerID": 611,
            "PredictedCategory": "Likely to Purchase",
            "PurchaseProbabilityFormatted": "82%",
            "ActualPurchaseStatus": "Unavailable",
            "Notice": "Saved holdout/test-set result; not live.",
        }
        with patch(
            "src.chatbot.query_handler.data_engine.get_purchase_prediction_details",
            return_value=prediction,
        ) as get_prediction:
            response = handle_question(
                "Purchase prediction, please.",
                context={"intent": "customer_details", "customer_id": 611},
            )
        self.assertEqual(response["intent"], "purchase_prediction_details")
        self.assertIn("not a live prediction", response["answer"])
        get_prediction.assert_called_once_with(611)

    def test_missing_context_asks_for_entity_without_gemini(self) -> None:
        with patch(
            "src.chatbot.query_handler.llm_client.initialize_gemini_client"
        ) as initialize:
            response = handle_question("What is its revenue?", context=None)
        self.assertEqual(response["intent"], "clarification")
        self.assertFalse(response["success"])
        self.assertIn("Which country", response["answer"])
        initialize.assert_not_called()

    def test_customer_followup_without_context_does_not_guess_customer(self) -> None:
        with patch(
            "src.chatbot.query_handler.llm_client.initialize_gemini_client"
        ) as initialize:
            response = handle_question("What is their RFM score?", context=None)
        self.assertEqual(response["intent"], "clarification")
        self.assertIn("CustomerID", response["answer"])
        self.assertIsNone(response["data"])
        initialize.assert_not_called()

    def test_unrelated_topic_does_not_reuse_old_country_context(self) -> None:
        context = {"intent": "revenue_by_country", "country": "United Kingdom"}
        with patch(
            "src.chatbot.query_handler.data_engine.get_total_orders",
            return_value=19960,
        ):
            response = handle_question("How many orders?", context=context)
        self.assertEqual(response["intent"], "total_orders")
        self.assertEqual(response["data"]["value"], 19960)
        self.assertIsNone(_context_after_response(response))

    def test_aggregate_segment_question_does_not_use_customer_context(self) -> None:
        with patch(
            "src.chatbot.query_handler.data_engine.get_customer_segment_counts",
            return_value=pd.DataFrame(
                [{"Segment": "Champions", "CustomerCount": 4}]
            ),
        ) as get_segments:
            response = handle_question(
                "What is their segment distribution?",
                context={"intent": "customer_rfm_details", "customer_id": 12347},
            )
        self.assertEqual(response["intent"], "customer_segment_counts")
        get_segments.assert_called_once_with()

    def test_streamlit_context_is_saved_only_for_one_customer_or_country(self) -> None:
        country_response = {
            "intent": "revenue_by_country",
            "success": True,
            "data": [{"Country": "United Kingdom", "Revenue": 12.0}],
        }
        customer_response = {
            "intent": "customer_details",
            "success": False,
            "data": {"CustomerID": 12347},
        }
        self.assertEqual(
            _context_after_response(country_response),
            {"intent": "revenue_by_country", "country": "United Kingdom"},
        )
        self.assertEqual(
            _context_after_response(customer_response),
            {"intent": "customer_details", "customer_id": 12347},
        )
        self.assertIsNone(
            _context_after_response(
                {
                    "intent": "revenue_by_country",
                    "success": True,
                    "data": [
                        {"Country": "United Kingdom", "Revenue": 12.0},
                        {"Country": "France", "Revenue": 8.0},
                    ],
                }
            )
        )

    def test_clear_chat_clears_messages_and_context(self) -> None:
        state = {
            CHAT_HISTORY_KEY: [{"role": "user", "content": "hello"}],
            CONVERSATION_CONTEXT_KEY: {
                "intent": "revenue_by_country",
                "country": "United Kingdom",
            },
        }
        _clear_chat_state(state)
        self.assertEqual(state[CHAT_HISTORY_KEY], [])
        self.assertIsNone(state[CONVERSATION_CONTEXT_KEY])


if __name__ == "__main__":
    unittest.main(verbosity=2)
