"""Tests for the Gemini service without external API calls."""

import unittest
from unittest.mock import MagicMock, patch

from backend.config import Settings
from backend.services.gemini_service import (
    GeminiServiceError,
    generate_response,
)
from backend.rag.retriever import RetrievedSource
from google.genai.errors import APIError


RETRIEVED_SOURCE = RetrievedSource(
    text="Evidence suggests reviewing access control records.",
    source="Evidence.xlsx",
    source_type="suggested_audit_evidence",
    standard="ISO/IEC 27001:2022",
    sheet="Sheet1",
    row=12,
)


class GeminiServiceTests(unittest.TestCase):
    @patch("backend.services.gemini_service.get_settings")
    @patch("backend.services.gemini_service.genai.Client")
    def test_generate_response_sends_chat_and_returns_text(
        self, client_factory: MagicMock, get_settings: MagicMock
    ) -> None:
        get_settings.return_value = Settings(
            app_name="test",
            app_env="test",
            log_level="INFO",
            gemini_api_key="test-key",
            gemini_model="gemini-test",
        )
        client = client_factory.return_value
        client.models.generate_content.return_value.text = "A test answer."

        answer = generate_response(
            [
                {"role": "user", "text": "Question"},
                {"role": "model", "text": "Earlier answer"},
                {"role": "user", "text": "Follow-up"},
            ],
            [RETRIEVED_SOURCE],
        )

        self.assertEqual(answer, "A test answer.")
        request = client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], "gemini-test")
        self.assertEqual(
            [content.role for content in request["contents"]],
            ["user", "model", "user"],
        )
        grounded_question = request["contents"][-1].parts[0].text
        self.assertIn(RETRIEVED_SOURCE.citation, grounded_question)
        self.assertIn(RETRIEVED_SOURCE.text, grounded_question)

    @patch("backend.services.gemini_service.get_settings")
    @patch("backend.services.gemini_service.genai.Client")
    def test_missing_api_key_does_not_create_client(
        self, client_factory: MagicMock, get_settings: MagicMock
    ) -> None:
        get_settings.return_value = Settings(
            app_name="test",
            app_env="test",
            log_level="INFO",
            gemini_api_key=None,
            gemini_model="gemini-test",
        )

        with self.assertRaisesRegex(GeminiServiceError, "API key is missing"):
            generate_response([{"role": "user", "text": "Question"}], [RETRIEVED_SOURCE])

        client_factory.assert_not_called()

    @patch("backend.services.gemini_service.get_settings")
    @patch("backend.services.gemini_service.genai.Client")
    def test_not_found_error_mentions_configured_model(
        self, client_factory: MagicMock, get_settings: MagicMock
    ) -> None:
        get_settings.return_value = Settings(
            app_name="test",
            app_env="test",
            log_level="INFO",
            gemini_api_key="test-key",
            gemini_model="gemini-retired",
        )
        client_factory.return_value.models.generate_content.side_effect = APIError(
            404,
            {"error": {"code": 404, "message": "model not found"}},
        )

        with self.assertRaisesRegex(
            GeminiServiceError, "Gemini model 'gemini-retired' was not found"
        ):
            generate_response([{"role": "user", "text": "Question"}], [RETRIEVED_SOURCE])


if __name__ == "__main__":
    unittest.main()
