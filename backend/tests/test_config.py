"""Tests for application configuration."""

from app.core.config import Settings


def test_settings_load_all_gemini_configuration_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "5")
    monkeypatch.setenv("GEMINI_RETRY_BASE_DELAY", "0.5")
    monkeypatch.setenv("GEMINI_RETRY_MAX_DELAY", "4.0")
    monkeypatch.setenv("GEMINI_TIMEOUT", "30")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key == "test-api-key"
    assert settings.gemini_model == "gemini-test-model"
    assert settings.gemini_max_retries == 5
    assert settings.gemini_retry_base_delay == 0.5
    assert settings.gemini_retry_max_delay == 4.0
    assert settings.gemini_timeout == 30.0
    assert settings.llm_provider == "gemini"


def test_settings_use_default_gemini_configuration(monkeypatch) -> None:
    for name in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_MAX_RETRIES",
        "GEMINI_RETRY_BASE_DELAY",
        "GEMINI_RETRY_MAX_DELAY",
        "GEMINI_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)

    # Disable .env explicitly so a developer's local values cannot affect defaults.
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_max_retries == 3
    assert settings.gemini_retry_base_delay == 1.0
    assert settings.gemini_retry_max_delay == 8.0
    assert settings.gemini_timeout == 60.0
