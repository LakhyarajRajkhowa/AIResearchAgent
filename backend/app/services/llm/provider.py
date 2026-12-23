
"""Provider-neutral interface for Large Language Models."""

from typing import Protocol


class LLMProvider(Protocol):
    """Common interface that all LLM providers must implement."""

    def generate_text(self, prompt: str) -> str:
        """Generate text from a prompt and return the response."""
        ...
