"""Reusable client for communicating with Google's Gemini API."""

from google import genai
from google.genai.errors import APIError

from app.services.llm.provider import LLMProvider

from app.core.config import Settings
from app.services.llm.errors import (
    LLMAuthenticationError,
    LLMEmptyResponseError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServiceError,
)

import time
import httpx

class GeminiClient(LLMProvider):
    """Handles communication with the Gemini API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

        self.client = genai.Client(
            api_key=self.settings.gemini_api_key,
        )

    def generate_text(self, prompt: str) -> str:
        """Generate text using Gemini with retry and exponential backoff."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        max_retries = self.settings.gemini_max_retries
        base_delay = self.settings.gemini_retry_base_delay
        max_delay = self.settings.gemini_retry_max_delay

        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=genai.types.GenerateContentConfig(
                        http_options=genai.types.HttpOptions(
                            timeout=int(self.settings.gemini_timeout * 1000),
                        ),
                    ),
                )

                if not response.text or not response.text.strip():
                    raise LLMEmptyResponseError(
                        "Gemini returned an empty response."
                    )

                return response.text

            except httpx.TimeoutException as error:
                try:
                    raise LLMServiceError(
                        "Gemini request timed out."
                    ) from error

                except LLMServiceError:
                    if attempt == max_retries:
                        raise

                    delay = min(
                        base_delay * (2**attempt),
                        max_delay,
                    )

                    time.sleep(delay)

            except APIError as error:
                try:
                    self._raise_mapped_error(error)

                except (LLMRateLimitError, LLMServiceError):
                    if attempt == max_retries:
                        raise

                    delay = min(
                        base_delay * (2**attempt),
                        max_delay,
                    )

                    time.sleep(delay)

        raise RuntimeError("Gemini request failed unexpectedly.")

    @staticmethod
    def _raise_mapped_error(error: APIError) -> None:
        """Translate Gemini API errors into application-level exceptions."""

        message = error.message or "Gemini API request failed."

        if error.code in (401, 403):
            raise LLMAuthenticationError(message) from error

        if error.code in (400, 404):
            raise LLMInvalidRequestError(message) from error

        if error.code == 429:
            raise LLMRateLimitError(message) from error

        if 500 <= error.code < 600:
            raise LLMServiceError(message) from error

        raise LLMError(message) from error