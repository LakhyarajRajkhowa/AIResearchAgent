"""Tests for application configuration."""

from app.core.config import Settings


def test_settings_load_gemini_configuration_from_environment(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")

    settings = Settings()

    assert settings.gemini_api_key == "test-api-key"
    assert settings.gemini_model == "gemini-test-model"


def test_settings_use_default_gemini_model(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    settings = Settings()

    assert settings.gemini_model == "gemini-3.5-flash-lite"