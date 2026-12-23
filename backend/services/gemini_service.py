from functools import lru_cache

from google import genai

from config import settings


class GeminiConfigurationError(RuntimeError):
    """Raised when a request needs Gemini but no API key is configured."""


@lru_cache
def get_client() -> genai.Client:
    """Create the SDK client only when an AI endpoint is called.

    This lets health checks and OpenAPI remain available before deployment
    secrets have been configured.
    """
    if not settings.GEMINI_API_KEY:
        raise GeminiConfigurationError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in backend/.env."
        )
    return genai.Client(api_key=settings.GEMINI_API_KEY)
