
"""Tests for the LLM provider interface."""

from unittest.mock import Mock

from app.services.llm.gemini_client import GeminiClient
from app.services.llm.provider import LLMProvider


def test_gemini_client_implements_provider_interface() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    provider: LLMProvider = gemini

    assert callable(provider.generate_text)


def test_provider_interface_returns_text() -> None:
    provider = Mock(spec=LLMProvider)
    provider.generate_text.return_value = "Research response"

    result = provider.generate_text("Research question")

    assert result == "Research response"
    provider.generate_text.assert_called_once_with(
        "Research question"
    )
