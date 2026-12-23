
"""Factory for creating configured LLM providers."""

from app.core.config import Settings, get_settings
from app.services.llm.gemini_client import GeminiClient
from app.services.llm.provider import LLMProvider


def create_llm_provider(
    settings: Settings | None = None,
) -> LLMProvider:
    """Create an LLM provider based on application settings."""

    settings = settings or get_settings()

    provider = settings.llm_provider.strip().lower()

    if provider == "gemini":
        return GeminiClient(settings=settings)

    raise ValueError(
        f"Unsupported LLM provider: '{provider}'."
    )
