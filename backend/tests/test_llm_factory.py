
"""Tests for the LLM provider factory."""

from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.services.llm.factory import create_llm_provider
from app.services.llm.gemini_client import GeminiClient


def test_factory_creates_gemini_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="test-api-key",
    )

    with patch(
        "app.services.llm.factory.GeminiClient"
    ) as mock_gemini:
        provider = create_llm_provider(settings)

    mock_gemini.assert_called_once_with(settings=settings)
    assert provider == mock_gemini.return_value


def test_factory_normalizes_provider_name() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="  GEMINI  ",
        gemini_api_key="test-api-key",
    )

    with patch(
        "app.services.llm.factory.GeminiClient"
    ) as mock_gemini:
        create_llm_provider(settings)

    mock_gemini.assert_called_once_with(settings=settings)


def test_factory_rejects_unsupported_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="unsupported",
        gemini_api_key="test-api-key",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider",
    ):
        create_llm_provider(settings)


def test_factory_uses_default_settings() -> None:
    with patch(
        "app.services.llm.factory.get_settings"
    ) as mock_get_settings:
        mock_settings = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="test-api-key",
        )
        mock_get_settings.return_value = mock_settings

        with patch(
            "app.services.llm.factory.GeminiClient"
        ) as mock_gemini:
            create_llm_provider()

    mock_get_settings.assert_called_once()
    mock_gemini.assert_called_once_with(settings=mock_settings)
