r"""Make one explicit Gemini API call to verify local configuration.

Run from the project root with the project's Python interpreter::

    .\.venv312\Scripts\python.exe scripts/test_gemini_connection.py

Importing this script does not initialize a client or make an API request.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot.llm_client import (  # noqa: E402
    GeminiConfigurationError,
    GeminiRequestError,
    GeminiResponseError,
    generate_text,
    initialize_gemini_client,
)


PROMPT = "Reply with exactly: Gemini connection successful."


def _print_api_diagnostic(error: GeminiRequestError) -> None:
    """Display the wrapper's sanitized diagnostic fields for this script only."""
    diagnostic = error.diagnostic
    print(f"Gemini API error: {error}")
    print(f"Exception class: {diagnostic.get('exception_class', 'Unknown')}")
    print(f"Message: {diagnostic.get('message', 'No safe message available.')}")
    status = diagnostic.get("http_status")
    if status is not None:
        print(f"HTTP status: {status}")
    details = diagnostic.get("api_details")
    if details:
        print(f"API details: {json.dumps(details, ensure_ascii=False)}")


def main() -> int:
    """Send the one-time verification prompt and print a safe result."""
    try:
        client = initialize_gemini_client()
        response_text = generate_text(client, PROMPT)
    except GeminiConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 1
    except GeminiRequestError as exc:
        _print_api_diagnostic(exc)
        return 1
    except GeminiResponseError as exc:
        print(f"Empty Gemini response: {exc}")
        return 1
    except Exception:
        # Keep unexpected SDK/environment details (and any credentials) private.
        print("Unexpected error while verifying the Gemini connection.")
        return 1

    print(response_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
