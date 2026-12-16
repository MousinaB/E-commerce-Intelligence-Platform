"""Minimal, explicit configuration and text calls for Google's Gemini API.

This module does not make a network request when imported. A request is sent
only when :func:`generate_text` is called.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "gemini-3.8-flash"
REQUEST_TIMEOUT_MS = 8_000
MAX_RETRY_ATTEMPTS = 1
_KNOWN_API_KEYS: set[str] = set()

_CREDENTIAL_PATTERN = re.compile(
    r"(?i)([\"']?(?:x-goog-api-key|api[_-]?key|authorization|"
    r"access[_-]?token|refresh[_-]?token|client[_-]?secret|password)[\"']?"
    r"\s*[:=]\s*)(?:[\"'][^\"']*[\"']|Bearer\s+[A-Za-z0-9._~+/=-]+|"
    r"[^,\s}\]]+)"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_GOOGLE_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_HEADERS_PATTERN = re.compile(r"(?is)\bheaders?\s*[:=]\s*\{[^}]*\}")
_REQUEST_PATTERN = re.compile(r"(?is)\brequest\s*[:=].*$")


class GeminiConfigurationError(RuntimeError):
    """Raised when the SDK or API key is not configured correctly."""


class GeminiRequestError(RuntimeError):
    """Raised when Gemini cannot complete a text-generation request."""

    def __init__(self, message: str, diagnostic: dict[str, Any] | None = None):
        super().__init__(message)
        # Normal chatbot callers see only the generic exception text. The
        # standalone diagnostic script can explicitly inspect this safe data.
        self.diagnostic = diagnostic or {}


class GeminiResponseError(RuntimeError):
    """Raised when Gemini returns no usable text."""


def _load_local_environment() -> None:
    """Load the project .env file when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        # Environment variables set by the shell remain fully supported.
        return

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _get_client_class() -> Any:
    """Import the official SDK lazily so module import has no side effects."""
    try:
        from google.genai import Client
    except ImportError as exc:
        raise GeminiConfigurationError(
            "Gemini SDK is unavailable. Install project requirements first."
        ) from exc
    return Client


def _get_http_options() -> Any:
    """Create SDK HTTP settings with a bounded timeout and no retries."""
    try:
        from google.genai import types
    except ImportError as exc:
        raise GeminiConfigurationError(
            "Gemini SDK is unavailable. Install project requirements first."
        ) from exc
    return types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=MAX_RETRY_ATTEMPTS),
    )


def _redact_sensitive_text(value: Any) -> str:
    """Convert a diagnostic value to text while stripping credentials/headers."""
    text = str(value)
    for secret in (*_KNOWN_API_KEYS, os.getenv("GEMINI_API_KEY", ""), os.getenv("GOOGLE_API_KEY", "")):
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = _HEADERS_PATTERN.sub("headers=[REDACTED]", text)
    text = _REQUEST_PATTERN.sub("request=[REDACTED]", text)
    text = _CREDENTIAL_PATTERN.sub(r"\1[REDACTED]", text)
    text = _BEARER_PATTERN.sub("Bearer [REDACTED]", text)
    return _GOOGLE_KEY_PATTERN.sub("[REDACTED]", text)


def _safe_status_code(*candidates: Any) -> int | None:
    """Find an HTTP status integer without exposing arbitrary SDK objects."""
    for candidate in candidates:
        if candidate is None:
            continue
        if not isinstance(candidate, (int, str)):
            candidate = getattr(candidate, "value", None)
        try:
            status = int(candidate)
        except (TypeError, ValueError):
            continue
        if 100 <= status <= 599:
            return status
    return None


def _safe_detail_value(value: Any) -> Any:
    """Keep only scalar/list/dict API details and redact every string value."""
    if isinstance(value, str):
        return _redact_sensitive_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        allowed = {"status", "message", "reason", "domain", "type", "code"}
        return {
            str(key): _safe_detail_value(item)
            for key, item in value.items()
            if str(key).lower() in allowed
        }
    if isinstance(value, (list, tuple)):
        return [_safe_detail_value(item) for item in value]
    return _redact_sensitive_text(value)


def _build_safe_diagnostic(exc: Exception) -> dict[str, Any]:
    """Extract useful SDK error fields without retaining request/header data."""
    response = getattr(exc, "response", None)
    response_json = getattr(exc, "response_json", None)
    api_error = response_json.get("error") if isinstance(response_json, Mapping) else None
    if not isinstance(api_error, Mapping):
        api_error = {}

    raw_message = getattr(exc, "message", None) or str(exc) or "No error message provided."
    status_code = _safe_status_code(
        getattr(exc, "status_code", None),
        getattr(response, "status_code", None),
        getattr(exc, "code", None),
        api_error.get("code"),
    )

    details: dict[str, Any] = {}
    for field in ("status", "message", "details"):
        value = api_error.get(field)
        if value is not None:
            details[field] = _safe_detail_value(value)
    direct_details = getattr(exc, "details", None)
    if direct_details and "details" not in details:
        details["details"] = _safe_detail_value(direct_details)

    return {
        "exception_class": type(exc).__name__,
        "message": _redact_sensitive_text(raw_message),
        "http_status": status_code,
        "api_details": details,
    }


def initialize_gemini_client(api_key: str | None = None) -> Any:
    """Create a Gemini client using an explicit key or ``GEMINI_API_KEY``.

    The key is never printed, logged, or included in raised error messages.
    """
    _load_local_environment()
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise GeminiConfigurationError(
            "GEMINI_API_KEY is missing. Set it in the environment or project .env file."
        )

    _KNOWN_API_KEYS.add(key)
    try:
        return _get_client_class()(
            api_key=key,
            http_options=_get_http_options(),
        )
    except GeminiConfigurationError:
        raise
    except Exception:
        # Avoid exposing key-bearing SDK exception details to logs or callers.
        raise GeminiConfigurationError(
            "Gemini client initialization failed. Check the SDK configuration."
        ) from None


def generate_text(
    client: Any,
    prompt: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send one text prompt to Gemini and return the generated response text.

    Args:
        client: Client returned by :func:`initialize_gemini_client`.
        prompt: Non-empty text prompt.
        model: Gemini model identifier.

    Raises:
        ValueError: If the prompt or model is empty.
        GeminiRequestError: If the API request fails.
        GeminiResponseError: If the response contains no text.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model must be a non-empty string.")

    try:
        response = client.models.generate_content(
            model=model.strip(),
            contents=prompt.strip(),
        )
    except Exception as exc:
        # Keep the public error friendly; diagnostics are opt-in in the test script.
        diagnostic = _build_safe_diagnostic(exc)
        raise GeminiRequestError(
            "Gemini text generation request failed.", diagnostic=diagnostic
        ) from None

    response_text = getattr(response, "text", None)
    if not isinstance(response_text, str) or not response_text.strip():
        raise GeminiResponseError("Gemini returned an empty text response.")
    return response_text.strip()
