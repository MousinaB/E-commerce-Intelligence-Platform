"""Rule-based-first question routing for the E-commerce Intelligence Platform.

Known questions use deterministic patterns and the read-only query functions in
:mod:`src.chatbot.data_engine`. Gemini is used only to classify unfamiliar
e-commerce phrasing; it never calculates or supplies business data.

Run an interactive terminal session from the project root with::

    python -m src.chatbot.query_handler
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from src.chatbot import data_engine, llm_client


SUPPORTED_QUESTION_HINT = (
    "Try asking about revenue, orders, unique customers, best-selling products, "
    "top customers, revenue by country, customer segments, RFM details for a "
    "CustomerID, or a saved purchase prediction for a CustomerID."
)

HELP_CATEGORIES = [
    {
        "category": "Sales",
        "examples": [
            "What was the total revenue?",
            "How many orders were placed?",
            "How many unique customers are there?",
            "Show sales by country.",
        ],
    },
    {
        "category": "Products and customers",
        "examples": [
            "What are the top 5 selling products?",
            "Show the 3 best customers by monetary value.",
        ],
    },
    {
        "category": "Customer analytics",
        "examples": [
            "How many customers are in each segment?",
            "Show RFM details for CustomerID 12347.",
        ],
    },
    {
        "category": "Saved purchase predictions",
        "examples": [
            "Show the purchase prediction for CustomerID 611.",
        ],
    },
]

GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon)(?: there)?$",
    re.IGNORECASE,
)

TOP_N_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

CUSTOMER_ID_PATTERNS = (
    re.compile(
        r"\bcustomer\s*id\s*(?:is|=|:|#)?\s*(\d+(?:\.0+)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcustomer\s+(?:number|no\.?)\s*(?:is|=|:|#)?\s*(\d+(?:\.0+)?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcustomer\s*#\s*(\d+(?:\.0+)?)\b", re.IGNORECASE),
    re.compile(r"\bcustomer\s+(\d+(?:\.0+)?)\b", re.IGNORECASE),
    re.compile(r"\bid\s*(?:is|=|:|#)\s*(\d+(?:\.0+)?)\b", re.IGNORECASE),
)

TOP_N_PATTERN = re.compile(
    r"\b(?:top|best|first)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)
TOP_N_TOKEN_PATTERN = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"

COUNTRY_REVENUE_PATTERNS = (
    r"\b(?:revenue|sales)\s+(?:by|per|across|for each)\s+(?:the\s+)?(?:country|countries)\b",
    r"\b(?:country|countries)\s+(?:wise\s+)?(?:revenue|sales)\b",
    r"\bwhich countries? (?:generated|had|earned|made) (?:the )?(?:most|highest) (?:revenue|sales)\b",
)
TOP_COUNTRY_REVENUE_PATTERNS = (
    r"\bwhich country (?:contributes?|generates?|generated|has|had) "
    r"(?:the )?(?:most|maximum|highest) (?:revenue|sales)\b",
    r"\bwhat is (?:our |the )?(?:top|highest|maximum) revenue generating country\b",
    r"\bshow me (?:the )?country with (?:the )?(?:maximum|highest|most) (?:sales|revenue)\b",
    r"\btop revenue generating country\b",
    r"\bcountry with (?:the )?(?:highest|maximum) (?:revenue|sales)\b",
    r"\btop country by (?:revenue|sales)\b",
)
COUNTRY_REVENUE_DETAIL_PATTERN = re.compile(r"^revenue for country (.+)$", re.I)
COUNTRY_FOLLOW_UP_PATTERNS = (
    r"\b(?:what is|what was|whats) its (?:revenue|sales)\b",
    r"\bhow much (?:does|did) (?:it|that country) (?:generate|make|earn)\b",
    r"\bshow me its (?:sales|revenue)\b",
    r"\b(?:what about|how about) its (?:revenue|sales)\b",
    r"^(?:and )?its (?:revenue|sales)$",
)
CUSTOMER_FOLLOW_UP_HINTS = re.compile(
    r"\b(?:rfm|segment|score|recency|frequency|monetary|profile|details|"
    r"purchase probability|purchase prediction|prediction|likely|buy|bought|"
    r"purchase|spend\w*|value|revenue|sales|history|activity|orders?)\b"
)
PRONOUN_PATTERN = re.compile(r"\b(?:it|its|they|their|them|he|his|him|she|her)\b")
ECOMMERCE_CONTEXT_PATTERN = re.compile(
    r"\b(?:retail|e commerce|business|company|store|shop|sales?|revenue|"
    r"turnover|income|takings|order\w*|transaction\w*|customer\w*|client\w*|"
    r"buyer\w*|shopper\w*|product\w*|item\w*|sku|stock|country|countries|"
    r"market\w*|segment\w*|rfm|purchase\w*|buy|bought|sell|sold|quantity|"
    r"basket\w*|invoice\w*|monetary|spend\w*|price\w*|merchandise|loyal\w*|"
    r"churn|predict\w*|recency|frequency|popular|salesperson)\b"
)
SEGMENT_COUNT_PATTERNS = (
    r"\bcustomer segments?\b",
    r"\bsegments?\s+(?:counts?|distribution|breakdown)\b",
    r"\b(?:count|counts|number|distribution|breakdown) of (?:customer )?segments?\b",
    r"\bhow many (?:customers )?(?:are )?(?:in )?(?:the )?(?:champions|loyal customers|potential loyalists|at risk|lost customers)\b",
    r"\b(?:champions|loyal customers|potential loyalists|at risk|lost customers) (?:count|counts)\b",
)
TOP_PRODUCT_PATTERNS = (
    r"\bwhich product sells? the most\b",
    r"\bwhat is (?:our )?best selling product\b",
    r"\bwhat is the most popular product\b",
    r"\bwhich product has the highest sales\b",
    r"\bshow me the number one product\b",
    rf"\btop(?:\s+{TOP_N_TOKEN_PATTERN})?\s+(?:selling\s+)?(?:products?|items?)\b",
    r"\bbest[ -]selling (?:products?|items?)\b",
    r"\bbest (?:products?|items?)\b",
    r"\bmost (?:sold|popular) (?:products?|items?)\b",
    r"\bpopular (?:products?|items?)\b",
    r"\b(?:products?|items?) that sell the most\b",
    r"\bwhich (?:products?|items?) (?:sold|sell) the most\b",
    r"\bwhat (?:products?|items?) sells? best\b",
)
SINGULAR_TOP_PRODUCT_PATTERNS = (
    r"\bwhich product sells? the most\b",
    r"\bwhat is (?:our )?best selling product\b",
    r"\bwhat is the most popular product\b",
    r"\bwhich product has the highest sales\b",
    r"\bshow me the number one product\b",
)
TOP_CUSTOMER_PATTERNS = (
    rf"\btop(?:\s+{TOP_N_TOKEN_PATTERN})?\s+customers?\b",
    r"\bbest customers?\b",
    r"\bhighest (?:(?:monetary|spending) )?value customers?\b",
    r"\bhighest spending customers?\b",
    r"\bmost valuable customers?\b",
    r"\bbiggest (?:customer )?spenders\b",
    r"\btop spenders\b",
    r"\bcustomers? with the highest (?:monetary|spending|value)\b",
    r"\bcustomers? who spent the most\b",
    r"\bwhich customer spent the most\b",
)
TOTAL_REVENUE_PATTERNS = (
    r"\b(?:total|overall|gross|net) (?:sales|revenue)\b",
    r"\b(?:sales|revenue) (?:total|overall)\b",
    r"\bhow much (?:are|is|was|were|did we make in) (?:the )?(?:sales|revenue)\b",
    r"\bhow much (?:sales|revenue)\b",
    r"\bwhat (?:is|was|were|are) (?:(?:the|our|company) )?(?:total )?(?:sales|revenue)\b",
    r"\b(?:show|report|display|calculate|tell me|give me) (?:me )?(?:(?:the|our) )?(?:total )?(?:sales|revenue)\b",
    r"\b(?:sales|revenue) (?:generated|earned|made|brought in)\b",
    r"\bhow much did (?:we|the store|the business|the company) (?:sell|earn|make)\b",
    r"^(?:revenue|sales)$",
)
TOTAL_ORDER_PATTERNS = (
    r"\b(?:total )?(?:how many|number of|count of|count|orders?) (?:the )?(?:customer )?orders?\b",
    r"\btotal orders?\b",
    r"\borders? (?:count|total)\b",
    r"^(?:orders?|order count)$",
)
UNIQUE_CUSTOMER_PATTERNS = (
    r"\b(?:total )?(?:unique|distinct|number of|how many|count of|count|customers?) (?:known )?customers?\b",
    r"\btotal customers?\b",
    r"\bcustomer count\b",
    r"\bcount customers\b",
)


def _response(
    intent: str,
    answer: str,
    data: Any = None,
    success: bool = True,
    message: str = "",
) -> dict[str, Any]:
    """Build the consistent response envelope used for every query result."""
    if not isinstance(answer, str) or not answer.strip():
        answer = "I could not produce a clear answer. Please rephrase your question."
    return {
        "intent": intent,
        "answer": answer,
        "data": data,
        "success": success,
        "message": message,
    }


def _normalize_question(question: str) -> str:
    """Normalize case, hyphens, punctuation, and whitespace for intent checks."""
    text = (
        question.casefold()
        .replace("’", "'")
        .replace("-", " ")
        .replace("_", " ")
    )
    text = re.sub(r"\bwhat s\b", "what is", text)
    text = re.sub(r"\bwhats\b", "what is", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    """Match complete words/phrases so unrelated substrings do not trigger intents."""
    return any(re.search(pattern, text) for pattern in patterns)


def _is_greeting(text: str) -> bool:
    """Return whether the entire message is a supported greeting."""
    return bool(GREETING_PATTERN.fullmatch(text))


def _is_help_question(text: str) -> bool:
    """Recognize direct help and capability questions without broad word matches."""
    patterns = (
        r"^(?:please )?help(?: me)?$",
        r"\bwhat can (?:you|i) do\b",
        r"\bwhat (?:questions|things) can i ask\b",
        r"\bwhat questions can you answer\b",
        r"\bhow many types of questions can you answer\b",
        r"\bwhat kind of questions can i ask\b",
        r"\bwhat can i ask\b",
        r"\bshow (?:me )?(?:the )?supported questions\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def _greeting_response() -> dict[str, Any]:
    """Return a friendly response that points users to supported capabilities."""
    return _response(
        "greeting",
        "Hello! I can answer questions about sales, products, customers, RFM "
        "segments, and saved purchase predictions. Ask \"What can you do?\" "
        "to see examples.",
    )


def _help_response() -> dict[str, Any]:
    """Return the supported topics and example questions in a categorized form."""
    category_text = "\n".join(
        f"- **{category['category']}:** " + "; ".join(category["examples"])
        for category in HELP_CATEGORIES
    )
    answer = (
        "I can answer 9 types of data questions:\n\n"
        f"{category_text}\n\n"
        "Purchase predictions are saved holdout/test-set results, not live "
        "predictions. Include a CustomerID for individual RFM or prediction details."
    )
    return _response(
        "help",
        answer,
        {
            "question_types": 9,
            "categories": HELP_CATEGORIES,
            "prediction_note": (
                "Saved holdout/test-set results; not live predictions."
            ),
        },
    )


def _extract_customer_id(question: str) -> tuple[int | None, bool]:
    """Return a numeric CustomerID and whether an ID label was mentioned."""
    for pattern in CUSTOMER_ID_PATTERNS:
        match = pattern.search(question)
        if match:
            token = match.group(1)
            try:
                numeric_id = float(token)
            except ValueError:
                return None, True
            if numeric_id.is_integer() and numeric_id > 0:
                return int(numeric_id), True
            return None, True

    # A labeled but malformed ID gets a useful validation response rather than
    # being interpreted as an unrelated question.
    if re.search(r"\bcustomer\s*id\b|\bcustomer\s+(?:number|no\.?)\b", question, re.I):
        return None, True
    return None, False


def _extract_top_n(question: str) -> int:
    """Read a requested top-N count, defaulting to five."""
    match = TOP_N_PATTERN.search(question)
    if not match:
        return 5
    token = match.group(1).lower()
    return int(token) if token.isdigit() else TOP_N_WORDS[token]


def _is_singular_product_request(question: str) -> bool:
    """Detect single-product asks while respecting explicit top-N requests."""
    if TOP_N_PATTERN.search(question):
        return False
    text = _normalize_question(question)
    if _matches_any(text, SINGULAR_TOP_PRODUCT_PATTERNS):
        return True
    return bool(re.search(r"\b(?:product|item|sku)\b", text))


def _format_customer_id(customer_id: Any) -> str:
    """Display customer IDs without thousands separators or decimal suffixes."""
    try:
        numeric_id = float(customer_id)
    except (TypeError, ValueError):
        return str(customer_id)
    return str(int(numeric_id)) if numeric_id.is_integer() else str(customer_id)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a query DataFrame into records with ordinary Python values."""
    safe_frame = frame.astype(object).where(pd.notna(frame), None)
    records = safe_frame.to_dict(orient="records")
    for record in records:
        for key, value in record.items():
            if hasattr(value, "item"):
                record[key] = value.item()
    return records


def _format_top_products(records: list[dict[str, Any]]) -> str:
    """Create a short readable answer from already-aggregated product rows."""
    if not records:
        return "No product results are available."
    if len(records) == 1:
        row = records[0]
        return (
            f"Top-selling product: {row['Description']} "
            f"(StockCode {row['StockCode']}, "
            f"{data_engine.format_number(row['QuantitySold'])} units)."
        )
    lines = [
        f"{row['Description']} (StockCode {row['StockCode']}): "
        f"{data_engine.format_number(row['QuantitySold'])} units"
        for row in records
    ]
    return "Top-selling products by quantity: " + "; ".join(lines)


def _format_top_customers(records: list[dict[str, Any]]) -> str:
    """Create a short readable answer from already-ranked customer rows."""
    if not records:
        return "No customer results are available."
    lines = [
        f"CustomerID {_format_customer_id(row['CustomerID'])}: "
        f"{data_engine.format_currency(row['Monetary'])} ({row['Segment']})"
        for row in records
    ]
    return "Top customers by monetary value: " + "; ".join(lines)


def _format_customer_rfm(details: dict[str, Any]) -> str:
    """Create a concise answer from a saved RFM detail record."""
    return (
        f"CustomerID {_format_customer_id(details['CustomerID'])} is in the "
        f"{details['Segment']} segment: Recency {data_engine.format_number(details['RecencyDays'])} days, "
        f"Frequency {data_engine.format_number(details['Frequency'])}, "
        f"Monetary {details['MonetaryFormatted']}, "
        f"RFM score {data_engine.format_number(details['RFMScore'])}."
    )


def _format_purchase_prediction(details: dict[str, Any]) -> str:
    """Create an answer that identifies saved predictions as test-set output."""
    customer = _format_customer_id(details["CustomerID"])
    answer = (
        f"Saved prediction for CustomerID {customer}: "
        f"{details['PredictedCategory']} with probability "
        f"{details['PurchaseProbabilityFormatted']}"
    )
    if details["ActualPurchaseStatus"] != "Unavailable":
        answer += f"; actual status: {details['ActualPurchaseStatus']}"
    answer += ". This is a saved holdout/test-set result, not a live prediction."
    return answer


def _detect_customer_intent(question: str) -> str | None:
    """Identify whether an ID-specific question asks for RFM or prediction data."""
    text = _normalize_question(question)
    _, has_customer_id = _extract_customer_id(question)
    prediction_patterns = (
        r"\bpurchase predictions?\b",
        r"\bpurchase probability\b",
        r"\bpurchase likelihood\b",
        r"\blikely to (?:buy|purchase)\b",
        r"\bless likely to (?:buy|purchase)\b",
        r"\bwill (?:they|this customer|the customer) (?:buy|purchase)\b",
        r"\bactual purchase status\b",
    )
    rfm_patterns = (
        r"\brfm\b",
        r"\bcustomer (?:recency|frequency|monetary|segment|details|profile)\b",
        r"\b(?:recency|frequency|monetary|segment) (?:for|of) (?:the )?customer\b",
        r"\bcustomer value\b",
    )

    generic_prediction = bool(re.search(r"\bpredict(?:ion|ions|ed)?\b", text))
    if _matches_any(text, prediction_patterns) or (has_customer_id and generic_prediction):
        return "purchase_prediction_details"
    has_rfm_term = has_customer_id and bool(
        re.search(r"\b(?:recency|frequency|monetary|segment|details|profile)\b", text)
    )
    if _matches_any(text, rfm_patterns) or has_rfm_term:
        return "customer_rfm_details"
    return None


def _handle_customer_query(
    intent: str,
    customer_id: int | None,
    id_label_present: bool,
) -> dict[str, Any]:
    """Resolve a customer detail request and return a standard response."""
    if not id_label_present:
        return _response(
            intent,
            "Please include a CustomerID so I can look up the customer.",
            success=False,
            message="CustomerID is required for individual customer details.",
        )
    if customer_id is None:
        return _response(
            intent,
            "The CustomerID is invalid. Please provide a positive whole-number ID.",
            success=False,
            message="CustomerID must be a positive integer.",
        )

    if intent == "customer_rfm_details":
        details = data_engine.get_customer_rfm_details(customer_id)
        if details is None:
            return _response(
                intent,
                f"No RFM record was found for CustomerID {customer_id}.",
                {"CustomerID": customer_id},
                success=False,
                message="The customer is not present in customer_rfm_segments.csv.",
            )
        return _response(intent, _format_customer_rfm(details), details)

    details = data_engine.get_purchase_prediction_details(customer_id)
    if details is None:
        return _response(
            intent,
            f"No saved purchase prediction was found for CustomerID {customer_id}.",
            {"CustomerID": customer_id},
            success=False,
            message=(
                "The customer is not present in the saved holdout/test-set "
                "prediction dataset."
            ),
        )
    return _response(
        intent,
        _format_purchase_prediction(details),
        details,
        message=details["Notice"],
    )


def _handle_rule_based_question(question: str) -> dict[str, Any]:
    """Route a question using the existing deterministic rules only.

    Supported topics include sales totals, product/customer rankings, country
    revenue, RFM segment counts, and CustomerID-specific RFM or saved prediction
    details. Unsupported questions return ``success=False`` without guessing.
    """
    if not isinstance(question, str) or not question.strip():
        return _response(
            "unsupported",
            "Please enter a question about the available retail datasets.",
            success=False,
            message="Question must be a non-empty string.",
        )

    text = _normalize_question(question)
    if _is_greeting(text):
        return _greeting_response()
    if _is_help_question(text):
        return _help_response()

    customer_id, id_label_present = _extract_customer_id(question)

    # Customer ID lookups take priority over aggregate customer questions.
    if id_label_present:
        customer_intent = _detect_customer_intent(question)
        if customer_intent:
            return _handle_customer_query(
                customer_intent,
                customer_id,
                id_label_present,
            )
        return _response(
            "customer_details",
            "Please specify whether you want RFM details or saved purchase prediction details.",
            {"CustomerID": customer_id} if customer_id is not None else None,
            success=False,
            message="The requested customer detail type is not clear.",
        )

    try:
        country_detail = COUNTRY_REVENUE_DETAIL_PATTERN.fullmatch(text)
        if country_detail:
            requested_country = country_detail.group(1).strip()
            country_rows = data_engine.get_revenue_by_country()
            matches = country_rows.loc[
                country_rows["Country"].astype(str).str.casefold()
                == requested_country.casefold()
            ]
            if matches.empty:
                return _response(
                    "revenue_by_country",
                    f"No revenue record was found for {requested_country}.",
                    success=False,
                    message="The country was not present in the processed retail data.",
                )
            records = _records(matches.head(1))
            row = records[0]
            return _response(
                "revenue_by_country",
                f"Revenue for {row['Country']} is "
                f"{data_engine.format_currency(row['Revenue'])}.",
                records,
            )

        if _matches_any(text, TOP_COUNTRY_REVENUE_PATTERNS):
            intent = "revenue_by_country"
            records = _records(data_engine.get_revenue_by_country(top_n=1))
            if not records:
                return _response(
                    intent,
                    "No country revenue data is available.",
                    records,
                    success=False,
                    message="The processed dataset returned no country revenue rows.",
                )
            top_country = records[0]
            answer = (
                f"{top_country['Country']} contributes the highest revenue: "
                f"{data_engine.format_currency(top_country['Revenue'])}."
            )
            return _response(intent, answer, records)

        if _matches_any(text, COUNTRY_REVENUE_PATTERNS):
            intent = "revenue_by_country"
            frame = data_engine.get_revenue_by_country()
            records = _records(frame)
            return _response(
                intent,
                f"Revenue by country is available for {len(records)} countries.",
                records,
            )

        if _matches_any(text, SEGMENT_COUNT_PATTERNS):
            intent = "customer_segment_counts"
            frame = data_engine.get_customer_segment_counts()
            records = _records(frame)
            summary = "; ".join(
                f"{row['Segment']}: {data_engine.format_number(row['CustomerCount'])}"
                for row in records
            )
            return _response(intent, f"Customer counts by segment: {summary}.", records)

        if _matches_any(text, TOP_PRODUCT_PATTERNS):
            intent = "top_selling_products"
            singular_product_request = _is_singular_product_request(question)
            top_n = 1 if singular_product_request else _extract_top_n(question)
            if top_n <= 0:
                return _response(
                    intent,
                    "The requested number of products must be greater than zero.",
                    success=False,
                    message="Top-N must be a positive integer.",
                )
            records = _records(data_engine.get_top_selling_products(top_n=top_n))
            return _response(intent, _format_top_products(records), records)

        if _matches_any(text, TOP_CUSTOMER_PATTERNS):
            intent = "top_customers"
            top_n = _extract_top_n(question)
            if top_n <= 0:
                return _response(
                    intent,
                    "The requested number of customers must be greater than zero.",
                    success=False,
                    message="Top-N must be a positive integer.",
                )
            records = _records(
                data_engine.get_top_customers_by_monetary(top_n=top_n)
            )
            return _response(intent, _format_top_customers(records), records)

        if _matches_any(text, TOTAL_REVENUE_PATTERNS):
            intent = "total_revenue"
            value = data_engine.get_total_revenue()
            return _response(
                intent,
                f"Total revenue is {data_engine.format_currency(value)}.",
                {"value": value, "formatted": data_engine.format_currency(value)},
            )

        if _matches_any(text, TOTAL_ORDER_PATTERNS):
            intent = "total_orders"
            value = data_engine.get_total_orders()
            return _response(
                intent,
                f"There are {data_engine.format_number(value)} unique orders.",
                {"value": value, "formatted": data_engine.format_number(value)},
            )

        if _matches_any(text, UNIQUE_CUSTOMER_PATTERNS):
            intent = "unique_customers"
            value = data_engine.get_unique_customers()
            return _response(
                intent,
                f"There are {data_engine.format_number(value)} unique customers.",
                {"value": value, "formatted": data_engine.format_number(value)},
            )

        # Ask for an ID only after aggregate customer questions have been tested.
        customer_intent = _detect_customer_intent(question)
        if customer_intent:
            return _handle_customer_query(customer_intent, None, False)

    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        return _response(
            intent if "intent" in locals() else "query_error",
            "I could not retrieve that result from the processed datasets.",
            success=False,
            message=str(exc),
        )

    return _response(
        "unsupported",
        "I cannot answer that question with the current rule set.",
        success=False,
        message=SUPPORTED_QUESTION_HINT,
    )


_GEMINI_INTENTS = {
    "total_revenue",
    "total_orders",
    "unique_customers",
    "top_selling_products",
    "top_customers",
    "revenue_by_country",
    "customer_segment_counts",
    "customer_rfm_details",
    "purchase_prediction_details",
}


def _interpret_question_with_gemini(question: str) -> dict[str, str] | None:
    """Ask Gemini only to classify an unsupported question, never answer it."""
    prompt = (
        "Classify the user's question for a retail analytics chatbot. Do not "
        "answer the question, calculate metrics, invent IDs, or provide facts. "
        "Return only one JSON object with keys decision and intent. decision "
        "must be supported, ambiguous, or unsupported. For supported, intent "
        "must be exactly one of: "
        + ", ".join(sorted(_GEMINI_INTENTS))
        + ". Use ambiguous when more than one intent fits or required intent "
        "is unclear. Use unsupported when the question is outside these topics. "
        "Question: "
        + json.dumps(question, ensure_ascii=False)
    )
    try:
        client = llm_client.initialize_gemini_client()
        raw_response = llm_client.generate_text(client, prompt)
        parsed = json.loads(raw_response)
    except Exception:
        # API/configuration details are intentionally not exposed to chat users.
        return None

    if not isinstance(parsed, dict):
        return None
    decision = parsed.get("decision")
    intent = parsed.get("intent")
    if decision not in {"supported", "ambiguous", "unsupported"}:
        return None
    if decision == "supported" and intent not in _GEMINI_INTENTS:
        return None
    return {"decision": decision, "intent": intent or ""}


def _canonical_question(intent: str, original_question: str) -> str | None:
    """Build a fixed rule-handler question using only values in user input."""
    canonical_questions = {
        "total_revenue": "What is total revenue?",
        "total_orders": "How many orders?",
        "unique_customers": "How many unique customers?",
        "revenue_by_country": "Revenue by country",
        "customer_segment_counts": "Customer segment counts",
    }
    if intent in canonical_questions:
        return canonical_questions[intent]

    customer_id, id_label_present = _extract_customer_id(original_question)
    if intent in {"customer_rfm_details", "purchase_prediction_details"}:
        if not id_label_present or customer_id is None:
            return None
        if intent == "customer_rfm_details":
            return f"Show RFM details for CustomerID {customer_id}."
        return f"Show saved purchase prediction for CustomerID {customer_id}."

    if intent == "top_selling_products":
        top_n = (
            1
            if _is_singular_product_request(original_question)
            else _extract_top_n(original_question)
        )
        return f"Show the top {top_n} selling products."

    if intent == "top_customers":
        return f"Show the top {_extract_top_n(original_question)} customers."
    return None


def _needs_gemini_fallback(question: str, rule_response: dict[str, Any]) -> bool:
    """Use Gemini for unknown questions and specific but unfamiliar customer asks."""
    if rule_response.get("intent") == "unsupported":
        return True
    if rule_response.get("intent") != "customer_details":
        return False
    text = _normalize_question(question)
    # Preserve the established generic lookup clarification (for example,
    # "Tell me about customer 12347") while allowing clearer novel phrasing.
    return bool(
        re.search(
            r"\b(?:recen\w*|frequen\w*|monetar\w*|spend\w*|purchas\w*|"
            r"buy|bought|order\w*|segment\w*|score\w*|predict\w*|"
            r"likelihood|loyal\w*|activit\w*|profile\w*|history|value)\b",
            text,
        )
    )


def _is_ecommerce_question(question: str) -> bool:
    """Avoid Gemini calls for clearly unrelated questions without retail context."""
    return bool(ECOMMERCE_CONTEXT_PATTERN.search(_normalize_question(question)))


def _out_of_scope_response() -> dict[str, Any]:
    """Return a concise scope explanation for unrelated questions."""
    answer = (
        "I can help with this platform’s e-commerce data: sales, products, "
        "customers, segments, RFM details, and saved purchase predictions."
    )
    return _response(
        "out_of_scope",
        answer,
        success=False,
        message="Please ask a question related to the e-commerce platform.",
    )


def _follow_up_kind(question: str) -> str | None:
    """Recognize short references that depend on a prior country/customer."""
    text = _normalize_question(question)
    if _extract_customer_id(question)[1]:
        return None
    aggregate_patterns = (
        COUNTRY_REVENUE_PATTERNS
        + TOP_COUNTRY_REVENUE_PATTERNS
        + SEGMENT_COUNT_PATTERNS
        + TOP_PRODUCT_PATTERNS
        + TOP_CUSTOMER_PATTERNS
        + TOTAL_REVENUE_PATTERNS
        + TOTAL_ORDER_PATTERNS
        + UNIQUE_CUSTOMER_PATTERNS
    )
    if _matches_any(text, aggregate_patterns):
        return None
    if _matches_any(text, COUNTRY_FOLLOW_UP_PATTERNS):
        return "country"
    if PRONOUN_PATTERN.search(text) and CUSTOMER_FOLLOW_UP_HINTS.search(text):
        return "customer"
    if re.search(r"\b(?:what about|tell me more about) (?:them|him|her)\b", text):
        return "customer"
    return None


def _customer_follow_up_intent(question: str) -> str | None:
    """Resolve a customer follow-up only when it names the requested detail."""
    text = _normalize_question(question)
    if re.search(
        r"\b(?:purchase probability|purchase prediction|prediction|likely to buy|"
        r"likely to purchase|buy again|purchase again)\b",
        text,
    ):
        return "purchase_prediction_details"
    if re.search(
        r"\b(?:rfm|segment|score|recency|frequency|monetary|profile|details|"
        r"spending|spend|value|revenue|sales|history|activity|orders?)\b",
        text,
    ):
        return "customer_rfm_details"
    return None


def _resolve_follow_up(
    question: str,
    context: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Resolve a contextual follow-up to a canonical rule-handler query."""
    kind = _follow_up_kind(question)
    if kind is None and isinstance(context, dict):
        customer_id = context.get("customer_id")
        text = _normalize_question(question)
        has_explicit_id = _extract_customer_id(question)[1]
        aggregate_customer_query = _matches_any(
            text,
            SEGMENT_COUNT_PATTERNS + UNIQUE_CUSTOMER_PATTERNS + TOP_CUSTOMER_PATTERNS,
        )
        if (
            isinstance(customer_id, int)
            and customer_id > 0
            and not has_explicit_id
            and not aggregate_customer_query
        ):
            direct_customer_intent = _detect_customer_intent(question)
            if direct_customer_intent:
                canonical = _canonical_question(
                    direct_customer_intent,
                    f"CustomerID {customer_id}",
                )
                if canonical:
                    return _handle_rule_based_question(canonical)
    if kind is None:
        return None

    if kind == "country":
        country = context.get("country") if isinstance(context, dict) else None
        if (
            isinstance(country, str)
            and country.strip()
            and context.get("intent") == "revenue_by_country"
        ):
            return _handle_rule_based_question(f"Revenue for country {country}.")
        return _response(
            "clarification",
            "Which country are you referring to? Please ask about a country’s revenue.",
            success=False,
            message="There is no recent country result in this chat to refer to.",
        )

    customer_id = context.get("customer_id") if isinstance(context, dict) else None
    if not isinstance(customer_id, int) or customer_id <= 0:
        return _response(
            "clarification",
            "Which customer are you referring to? Please provide a CustomerID.",
            success=False,
            message="There is no recent customer lookup in this chat.",
        )

    customer_intent = _customer_follow_up_intent(question)
    if customer_intent is None:
        return _response(
            "customer_details",
            "Would you like this customer’s RFM details or saved purchase prediction?",
            {"CustomerID": customer_id},
            success=False,
            message="Please specify RFM details or saved purchase prediction.",
        )
    canonical = _canonical_question(customer_intent, f"CustomerID {customer_id}")
    if canonical is None:
        return _response(
            "clarification",
            "Please clarify which customer detail you want.",
            {"CustomerID": customer_id},
            success=False,
        )
    return _handle_rule_based_question(canonical)


def handle_question(
    question: str,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Try deterministic routing first, then use Gemini only for classification.

    Gemini never supplies business results. It can only map an otherwise
    unsupported question to a fixed canonical query routed through this module's
    existing data-engine functions.
    """
    if isinstance(question, str) and question.strip():
        contextual_response = _resolve_follow_up(question, context)
        if contextual_response is not None:
            return contextual_response

    rule_response = _handle_rule_based_question(question)
    if not _needs_gemini_fallback(question, rule_response):
        return rule_response
    if not isinstance(question, str) or not question.strip():
        return rule_response
    if not _is_ecommerce_question(question):
        return _out_of_scope_response()

    interpretation = _interpret_question_with_gemini(question)
    if not interpretation:
        return rule_response

    if interpretation["decision"] == "unsupported":
        return _response(
            "unsupported",
            "I can help with retail sales, products, customers, segments, RFM "
            "details, or saved purchase predictions. Could you rephrase your "
            "question around one of those topics?",
            success=False,
            message="The question is outside the supported analytics topics.",
        )
    if interpretation["decision"] == "ambiguous":
        customer_id, id_label_present = _extract_customer_id(question)
        return _response(
            "clarification",
            "I’m not sure which supported data question you mean. Please clarify "
            "whether you’re asking about sales, products, customer segments, "
            "RFM details, or a saved purchase prediction.",
            {"CustomerID": customer_id}
            if id_label_present and customer_id is not None
            else None,
            success=False,
            message="The question is ambiguous; no business data was retrieved.",
        )

    canonical = _canonical_question(interpretation["intent"], question)
    if canonical is None:
        customer_id, id_label_present = _extract_customer_id(question)
        if interpretation["intent"] in {
            "customer_rfm_details",
            "purchase_prediction_details",
        }:
            if id_label_present and customer_id is not None:
                # Keep the customer's ID when clarification is needed.
                return _response(
                    "customer_details",
                    "Please specify whether you want RFM details or saved purchase prediction details.",
                    {"CustomerID": customer_id},
                    success=False,
                    message="The requested customer detail type is not clear.",
                )
            return _response(
                "clarification",
                "Please include the CustomerID for the individual customer lookup.",
                success=False,
                message="CustomerID is required for this query.",
            )
        return rule_response

    canonical_response = _handle_rule_based_question(canonical)
    return canonical_response if canonical_response.get("intent") != "unsupported" else rule_response


def main() -> int:
    """Run a small interactive terminal interface for trying chatbot queries."""
    print("E-commerce data query demo. Type 'exit' to quit.")
    try:
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            result = handle_question(question)
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
