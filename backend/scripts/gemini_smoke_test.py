"""Manual smoke test for Gemini API connectivity."""

from app.services.llm.gemini_client import GeminiClient


def main() -> None:
    print("Initializing Gemini client...")

    gemini = GeminiClient()

    print(f"Using model: {gemini.settings.gemini_model}")
    print("Sending request to Gemini...")

    response = gemini.generate_text(
        "Explain what an API is in two sentences."
    )

    print("\nGemini response:")
    print(response)


if __name__ == "__main__":
    main()