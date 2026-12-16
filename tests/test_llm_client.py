"""Mocked tests for Gemini configuration and text generation.

Run from the project root with::

    python -m unittest tests.test_llm_client -v
"""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import llm_client  # noqa: E402


class GeminiClientTests(unittest.TestCase):
    """Check the SDK wrapper without credentials or network access."""

    def setUp(self) -> None:
        self.no_dotenv = patch("src.chatbot.llm_client._load_local_environment")
        self.no_dotenv.start()
        self.addCleanup(self.no_dotenv.stop)

    def test_missing_api_key_has_safe_configuration_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                llm_client.GeminiConfigurationError, "GEMINI_API_KEY is missing"
            ):
                llm_client.initialize_gemini_client()

    def test_client_initializes_from_environment_key(self) -> None:
        fake_client = Mock(name="gemini_client")
        client_class = Mock(return_value=fake_client)
        http_options = object()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("src.chatbot.llm_client._get_client_class", return_value=client_class),
            patch("src.chatbot.llm_client._get_http_options", return_value=http_options),
        ):
            result = llm_client.initialize_gemini_client()
        self.assertIs(result, fake_client)
        client_class.assert_called_once_with(
            api_key="test-key",
            http_options=http_options,
        )

    def test_http_options_bound_timeout_and_retry_count(self) -> None:
        from google.genai import types

        options = llm_client._get_http_options()
        self.assertEqual(options.timeout, llm_client.REQUEST_TIMEOUT_MS)
        self.assertEqual(options.retry_options.attempts, llm_client.MAX_RETRY_ATTEMPTS)
        self.assertEqual(llm_client.MAX_RETRY_ATTEMPTS, 1)

    def test_generate_text_uses_sdk_and_returns_text(self) -> None:
        fake_client = Mock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="  Hello from Gemini.  "
        )
        result = llm_client.generate_text(fake_client, "  Say hello  ")
        self.assertEqual(result, "Hello from Gemini.")
        fake_client.models.generate_content.assert_called_once_with(
            model=llm_client.DEFAULT_MODEL,
            contents="Say hello",
        )

    def test_api_error_is_wrapped_without_leaking_error_details(self) -> None:
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = RuntimeError(
            "request failed with key=do-not-leak"
        )
        with self.assertRaises(llm_client.GeminiRequestError) as caught:
            llm_client.generate_text(fake_client, "hello")
        self.assertNotIn("do-not-leak", str(caught.exception))
        self.assertEqual(caught.exception.diagnostic["exception_class"], "RuntimeError")
        self.assertIn("request failed", caught.exception.diagnostic["message"])

    def test_timeout_is_wrapped_as_a_safe_api_failure(self) -> None:
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = TimeoutError("request timed out")
        with self.assertRaises(llm_client.GeminiRequestError) as caught:
            llm_client.generate_text(fake_client, "hello")
        self.assertEqual(caught.exception.diagnostic["exception_class"], "TimeoutError")
        self.assertIn("timed out", caught.exception.diagnostic["message"])
        self.assertEqual(str(caught.exception), "Gemini text generation request failed.")

    def test_diagnostic_extracts_status_and_safe_api_details(self) -> None:
        class MockApiError(Exception):
            def __init__(self) -> None:
                super().__init__(
                    "403 API key secret-key-value rejected; "
                    "headers={'Authorization': 'Bearer private-token'}; "
                    "request=full-request-object"
                )
                self.code = 403
                self.response_json = {
                    "error": {
                        "code": 403,
                        "status": "PERMISSION_DENIED",
                        "message": "API key secret-key-value rejected",
                        "details": [
                            {
                                "reason": "API_KEY_INVALID",
                                "domain": "googleapis.com",
                                "metadata": {"credential": "private-token"},
                            }
                        ],
                    }
                }

        fake_client = Mock()
        fake_client.models.generate_content.side_effect = MockApiError()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "secret-key-value"}):
            with self.assertRaises(llm_client.GeminiRequestError) as caught:
                llm_client.generate_text(fake_client, "hello")

        diagnostic = caught.exception.diagnostic
        rendered = repr(diagnostic)
        self.assertEqual(diagnostic["exception_class"], "MockApiError")
        self.assertEqual(diagnostic["http_status"], 403)
        self.assertEqual(diagnostic["api_details"]["status"], "PERMISSION_DENIED")
        self.assertIn("API_KEY_INVALID", rendered)
        for private_value in (
            "secret-key-value",
            "private-token",
            "full-request-object",
            "metadata",
        ):
            self.assertNotIn(private_value, rendered)
        # The ordinary exception stays generic; detail display is opt-in.
        self.assertEqual(str(caught.exception), "Gemini text generation request failed.")

    def test_connection_script_prints_only_sanitized_diagnostics(self) -> None:
        from scripts import test_gemini_connection

        diagnostic = {
            "exception_class": "MockApiError",
            "message": "Access denied [REDACTED]",
            "http_status": 403,
            "api_details": {"status": "PERMISSION_DENIED"},
        }
        api_error = llm_client.GeminiRequestError(
            "Gemini text generation request failed.", diagnostic=diagnostic
        )
        output = StringIO()
        with (
            patch.object(test_gemini_connection, "initialize_gemini_client"),
            patch.object(
                test_gemini_connection,
                "generate_text",
                side_effect=api_error,
            ),
            redirect_stdout(output),
        ):
            result = test_gemini_connection.main()

        self.assertEqual(result, 1)
        self.assertIn("Exception class: MockApiError", output.getvalue())
        self.assertIn("HTTP status: 403", output.getvalue())
        self.assertIn("PERMISSION_DENIED", output.getvalue())
        self.assertNotIn("api_key", output.getvalue().lower())

    def test_empty_response_is_reported(self) -> None:
        fake_client = Mock()
        fake_client.models.generate_content.return_value = SimpleNamespace(text=" ")
        with self.assertRaises(llm_client.GeminiResponseError):
            llm_client.generate_text(fake_client, "hello")

    def test_empty_prompt_is_rejected_before_api_call(self) -> None:
        fake_client = Mock()
        with self.assertRaisesRegex(ValueError, "Prompt must be"):
            llm_client.generate_text(fake_client, "  ")
        fake_client.models.generate_content.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
