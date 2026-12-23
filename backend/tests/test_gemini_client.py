import httpx
import pytest
from unittest.mock import Mock
from unittest.mock import call, patch

from google.genai.errors import APIError
from app.services.llm.gemini_client import GeminiClient

from app.services.llm.errors import (
    LLMAuthenticationError,
    LLMEmptyResponseError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServiceError,
)


@pytest.mark.parametrize(
    ("status_code", "expected_exception"),
    [
        (401, LLMAuthenticationError),
        (403, LLMAuthenticationError),
        (400, LLMInvalidRequestError),
        (404, LLMInvalidRequestError),
        (429, LLMRateLimitError),
        (500, LLMServiceError),
        (503, LLMServiceError),
        (418, LLMError),
    ],
)
def test_gemini_api_errors_are_mapped(
    status_code: int,
    expected_exception: type[Exception],
) -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    # Provide the settings normally initialized by __init__.
    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()

    gemini.client.models.generate_content.side_effect = APIError(
        status_code,
        {"message": "Simulated Gemini API failure."},
    )

    with pytest.raises(expected_exception):
        gemini.generate_text("Test prompt")

def test_generate_text_retries_after_service_error() -> None:
    gemini = GeminiClient.__new__(GeminiClient)
    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0
    gemini.client = Mock()

    gemini.client.models.generate_content.side_effect = [
        APIError(503, {"message": "Temporary failure"}),
        Mock(text="Successful response"),
    ]

    result = gemini.generate_text("Test prompt")

    assert result == "Successful response"
    assert gemini.client.models.generate_content.call_count == 2


def test_generate_text_does_not_retry_authentication_error() -> None:
    gemini = GeminiClient.__new__(GeminiClient)
    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0
    gemini.client = Mock()

    gemini.client.models.generate_content.side_effect = APIError(
        401,
        {"message": "Invalid API key"},
    )

    with pytest.raises(LLMAuthenticationError):
        gemini.generate_text("Test prompt")

    assert gemini.client.models.generate_content.call_count == 1

def test_generate_text_uses_exponential_backoff() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.side_effect = [
        APIError(503, {"message": "Failure 1"}),
        APIError(503, {"message": "Failure 2"}),
        APIError(503, {"message": "Failure 3"}),
        Mock(text="Successful response"),
    ]

    with patch("app.services.llm.gemini_client.time.sleep") as mock_sleep:
        result = gemini.generate_text("Test prompt")

    assert result == "Successful response"
    assert gemini.client.models.generate_content.call_count == 4

    assert mock_sleep.call_args_list == [
        call(1.0),
        call(2.0),
        call(4.0),
    ]

def test_generate_text_rejects_empty_response() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.return_value = Mock(text="   ")

    with pytest.raises(LLMEmptyResponseError):
        gemini.generate_text("Test prompt")

    assert gemini.client.models.generate_content.call_count == 1

def test_generate_text_retries_after_timeout() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.side_effect = [
        httpx.TimeoutException("Request timed out"),
        Mock(text="Successful response"),
    ]

    with patch("app.services.llm.gemini_client.time.sleep"):
        result = gemini.generate_text("Test prompt")

    assert result == "Successful response"
    assert gemini.client.models.generate_content.call_count == 2

def test_generate_text_stops_after_max_retries() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.side_effect = [
        APIError(503, {"message": "Failure 1"}),
        APIError(503, {"message": "Failure 2"}),
        APIError(503, {"message": "Failure 3"}),
        APIError(503, {"message": "Failure 4"}),
    ]

    with patch("app.services.llm.gemini_client.time.sleep"):
        with pytest.raises(LLMServiceError):
            gemini.generate_text("Test prompt")

    assert gemini.client.models.generate_content.call_count == 4

def test_generate_text_retries_after_rate_limit() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 3
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 8.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.side_effect = [
        APIError(429, {"message": "Rate limit exceeded"}),
        Mock(text="Successful response"),
    ]

    with patch("app.services.llm.gemini_client.time.sleep"):
        result = gemini.generate_text("Test prompt")

    assert result == "Successful response"
    assert gemini.client.models.generate_content.call_count == 2

def test_generate_text_respects_maximum_backoff_delay() -> None:
    gemini = GeminiClient.__new__(GeminiClient)

    gemini.settings = Mock()
    gemini.settings.gemini_model = "gemini-3.5-flash-lite"
    gemini.settings.gemini_max_retries = 4
    gemini.settings.gemini_retry_base_delay = 1.0
    gemini.settings.gemini_retry_max_delay = 2.0
    gemini.settings.gemini_timeout = 60.0

    gemini.client = Mock()
    gemini.client.models.generate_content.side_effect = [
        APIError(503, {"message": "Failure 1"}),
        APIError(503, {"message": "Failure 2"}),
        APIError(503, {"message": "Failure 3"}),
        APIError(503, {"message": "Failure 4"}),
        Mock(text="Successful response"),
    ]

    with patch(
        "app.services.llm.gemini_client.time.sleep"
    ) as mock_sleep:
        result = gemini.generate_text("Test prompt")

    assert result == "Successful response"

    assert mock_sleep.call_args_list == [
        call(1.0),
        call(2.0),
        call(2.0),
        call(2.0),
    ]