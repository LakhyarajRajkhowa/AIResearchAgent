"""Tests for the reusable Gemini client."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app.core.config import Settings
from app.services.llm.gemini_client import GeminiClient


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        gemini_api_key="test-api-key",
        gemini_model="gemini-test-model",
    )


@patch("app.services.llm.gemini_client.genai.Client")
def test_client_initializes_gemini_sdk(mock_genai_client, test_settings):
    GeminiClient(settings=test_settings)

    mock_genai_client.assert_called_once_with(
        api_key="test-api-key",
    )


@patch("app.services.llm.gemini_client.genai.Client")
def test_generate_text_returns_gemini_response(
    mock_genai_client,
    test_settings,
):
    mock_sdk_client = Mock()
    mock_sdk_client.models.generate_content.return_value = (
        SimpleNamespace(text="An API enables software communication.")
    )
    mock_genai_client.return_value = mock_sdk_client

    gemini = GeminiClient(settings=test_settings)
    result = gemini.generate_text("What is an API?")

    assert result == "An API enables software communication."

    mock_sdk_client.models.generate_content.assert_called_once_with(
        model="gemini-test-model",
        contents="What is an API?",
    )


@patch("app.services.llm.gemini_client.genai.Client")
def test_generate_text_rejects_empty_prompt(
    mock_genai_client,
    test_settings,
):
    gemini = GeminiClient(settings=test_settings)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        gemini.generate_text("   ")

    mock_genai_client.return_value.models.generate_content.assert_not_called()


@patch("app.services.llm.gemini_client.genai.Client")
def test_generate_text_rejects_empty_response(
    mock_genai_client,
    test_settings,
):
    mock_sdk_client = Mock()
    mock_sdk_client.models.generate_content.return_value = (
        SimpleNamespace(text=None)
    )
    mock_genai_client.return_value = mock_sdk_client

    gemini = GeminiClient(settings=test_settings)

    with pytest.raises(RuntimeError, match="empty response"):
        gemini.generate_text("What is an API?")