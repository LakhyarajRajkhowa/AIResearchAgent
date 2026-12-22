"""Reusable client for communicating with Google's Gemini API."""

from google import genai

from app.core.config import Settings


class GeminiClient:
    """Handles communication with the Gemini API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

        self.client = genai.Client(
            api_key=self.settings.gemini_api_key,
        )

    def generate_text(self, prompt: str) -> str:
        """Generate text using the configured Gemini model."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text