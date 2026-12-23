"""Application-level exceptions for LLM providers."""


class LLMError(Exception):
    """Base exception for LLM-related failures."""


class LLMAuthenticationError(LLMError):
    """Authentication or permission failure."""


class LLMInvalidRequestError(LLMError):
    """The request or model configuration is invalid."""


class LLMRateLimitError(LLMError):
    """The provider's rate limit or quota was exceeded."""


class LLMServiceError(LLMError):
    """The provider is temporarily unavailable."""

class LLMEmptyResponseError(LLMError):
    """The provider returned no usable text."""