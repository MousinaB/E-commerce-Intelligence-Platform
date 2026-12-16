"""Streamlit chat interface for the rule-based project data query handler."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.chatbot.query_handler import handle_question


CHAT_HISTORY_KEY = "ai_chatbot_messages"
CONVERSATION_CONTEXT_KEY = "ai_chatbot_context"

SUGGESTED_QUESTIONS = (
    "What is total revenue?",
    "Show me the top 5 selling products",
    "Show customer segment counts",
    "Show RFM details for CustomerID 12347",
    "What is the purchase prediction for CustomerID 611?",
)


def _customer_detail_table(intent: str, data: dict[str, Any]) -> pd.DataFrame:
    """Create a compact, readable table for customer-specific responses."""
    if intent == "customer_rfm_details":
        row = {
            "CustomerID": data.get("CustomerID"),
            "Customer Segment": data.get("Segment", "Unknown"),
            "Recency (days)": data.get("RecencyDays"),
            "Frequency": data.get("Frequency"),
            "Monetary (GBP)": data.get("MonetaryFormatted", "N/A"),
            "RFM Score": data.get("RFMScore"),
        }
    else:
        row = {
            "CustomerID": data.get("CustomerID"),
            "Predicted Category": data.get("PredictedCategory", "Unknown"),
            "Purchase Probability": data.get("PurchaseProbabilityFormatted", "N/A"),
            "Actual Purchase Status": data.get("ActualPurchaseStatus", "Unavailable"),
            "Prediction Basis": data.get("PredictionBasis", "Saved test-set output"),
        }
    return pd.DataFrame([row])


def _render_tabular_data(records: list[dict[str, Any]]) -> None:
    """Render query records with friendly headings and numeric formatting."""
    if not records:
        return

    table = pd.DataFrame(records).rename(
        columns={
            "StockCode": "Stock Code",
            "QuantitySold": "Quantity Sold",
            "Revenue": "Revenue (GBP)",
            "Monetary": "Monetary (GBP)",
            "CustomerCount": "Customer Count",
        }
    )
    column_config: dict[str, Any] = {}
    if "CustomerID" in table.columns:
        column_config["CustomerID"] = st.column_config.NumberColumn(
            "CustomerID", format="%.0f"
        )
    for column in ("Revenue (GBP)", "Monetary (GBP)"):
        if column in table.columns:
            column_config[column] = st.column_config.NumberColumn(
                column, format="£%.2f"
            )
    for column in ("Quantity Sold", "Customer Count"):
        if column in table.columns:
            column_config[column] = st.column_config.NumberColumn(
                column, format="%.0f"
            )

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config=column_config,
    )


def _render_response(response: dict[str, Any]) -> None:
    """Render an answer, helpful status, and any structured query results."""
    answer = response.get("answer", "I could not create a response.")
    st.markdown(str(answer))

    message = response.get("message", "")
    intent = response.get("intent", "")
    if message:
        if intent == "purchase_prediction_details" and response.get("success"):
            st.info(str(message))
        elif not response.get("success"):
            st.caption(str(message))

    data = response.get("data")
    if not response.get("success") or data is None:
        return

    if intent in {"customer_rfm_details", "purchase_prediction_details"} and isinstance(data, dict):
        st.dataframe(
            _customer_detail_table(intent, data),
            hide_index=True,
            use_container_width=True,
        )
    elif isinstance(data, list) and data and isinstance(data[0], dict):
        _render_tabular_data(data)


def _context_after_response(response: dict[str, Any]) -> dict[str, Any] | None:
    """Retain only a single unambiguous country or customer for follow-ups."""
    if not isinstance(response, dict):
        return None
    intent = response.get("intent")
    data = response.get("data")

    if intent == "revenue_by_country" and response.get("success"):
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            country = data[0].get("Country")
            if isinstance(country, str) and country.strip():
                return {"intent": "revenue_by_country", "country": country}

    if intent in {
        "customer_details",
        "customer_rfm_details",
        "purchase_prediction_details",
        "clarification",
    } and isinstance(data, dict):
        customer_id = data.get("CustomerID")
        try:
            numeric_id = float(customer_id)
        except (TypeError, ValueError):
            return None
        if numeric_id.is_integer() and numeric_id > 0:
            return {"intent": str(intent), "customer_id": int(numeric_id)}

    # An unrelated, aggregate, unsupported, or ambiguous new request clears
    # the old entity so a later pronoun cannot attach to stale context.
    return None


def _clear_chat_state(session_state: Any) -> None:
    """Clear both visible messages and the entity used for follow-up resolution."""
    session_state[CHAT_HISTORY_KEY] = []
    session_state[CONVERSATION_CONTEXT_KEY] = None


def render_chatbot_page() -> None:
    """Render the AI Chatbot page while routing all query logic to query_handler."""
    if CHAT_HISTORY_KEY not in st.session_state:
        st.session_state[CHAT_HISTORY_KEY] = []
    if CONVERSATION_CONTEXT_KEY not in st.session_state:
        st.session_state[CONVERSATION_CONTEXT_KEY] = None

    title_column, clear_column = st.columns([5, 1])
    with title_column:
        st.subheader("AI Chatbot")
        st.caption("Ask questions about sales, customers, segments, and saved predictions.")
    with clear_column:
        if st.button("Clear Chat", key="ai_chatbot_clear"):
            _clear_chat_state(st.session_state)
            st.rerun()

    suggested_question: str | None = None
    if not st.session_state[CHAT_HISTORY_KEY]:
        st.markdown("**Suggested questions**")
        suggestion_columns = st.columns(2)
        for index, question in enumerate(SUGGESTED_QUESTIONS):
            with suggestion_columns[index % 2]:
                if st.button(
                    question,
                    key=f"ai_chatbot_suggestion_{index}",
                    width="stretch",
                ):
                    suggested_question = question

    for entry in st.session_state[CHAT_HISTORY_KEY]:
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.markdown(entry["content"])
            else:
                _render_response(entry["response"])

    prompt = st.chat_input(
        "Ask a question about the retail data...",
        key="ai_chatbot_input",
    )
    question = suggested_question or prompt
    if not question:
        return

    st.session_state[CHAT_HISTORY_KEY].append(
        {"role": "user", "content": question}
    )
    try:
        response = handle_question(
            question,
            context=st.session_state[CONVERSATION_CONTEXT_KEY],
        )
    except Exception:
        # Keep unexpected errors in the UI friendly; details can be logged later.
        response = {
            "intent": "internal_error",
            "answer": "I encountered an issue while processing that question. Please try again.",
            "data": None,
            "success": False,
            "message": "The query handler raised an unexpected error.",
        }
    st.session_state[CONVERSATION_CONTEXT_KEY] = _context_after_response(response)
    st.session_state[CHAT_HISTORY_KEY].append(
        {"role": "assistant", "response": response}
    )

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        _render_response(response)
