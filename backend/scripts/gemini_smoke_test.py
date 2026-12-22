"""Manual smoke test for Gemini API connectivity."""

from google import genai

from app.core.config import Settings


def main() -> None:
    print("Loading application settings...")

    settings = Settings()

    print(f"Using model: {settings.gemini_model}")
    print("Initializing Gemini client...")

    client = genai.Client(
        api_key=settings.gemini_api_key,
    )

    print("Sending request to Gemini...")

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents="Explain what an API is in two sentences.",
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    print("\nGemini response:")
    print(response.text)


if __name__ == "__main__":
    main()
