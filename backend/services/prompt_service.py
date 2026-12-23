from pathlib import Path
import logging
import time
from typing import TypeVar

from google.genai import types
from pydantic import BaseModel, ValidationError

from config import settings
from services.gemini_service import get_client


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
ModelOutput = TypeVar("ModelOutput", bound=BaseModel)
logger = logging.getLogger(__name__)


class GeminiResponseError(RuntimeError):
    """Raised when Gemini cannot provide a valid structured tutor response."""


def load_prompt(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8")


def render_prompt(filename: str, **values: object) -> str:
    """Substitute named placeholders without treating JSON braces as syntax."""
    prompt = load_prompt(filename)
    for name, value in values.items():
        prompt = prompt.replace("{" + name + "}", str(value))
    return prompt


def generate_structured_content(
    *,
    prompt: str,
    response_model: type[ModelOutput],
    media_part: types.Part | None = None,
) -> ModelOutput:
    try:
        response = None
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = get_client().models.generate_content(
                    model=settings.GEMINI_MODEL,
                    contents=[prompt, media_part] if media_part else prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        response_mime_type="application/json",
                        response_schema=response_model,
                    ),
                )
                break
            except Exception as error:
                last_error = error
                if attempt == 2:
                    raise
                logger.warning(
                    "Gemini request failed (attempt %s/3): %s", attempt + 1, error
                )
                time.sleep(attempt + 1)

        if response is None:
            raise last_error or RuntimeError("Gemini did not return a response.")
        if response.parsed is not None:
            return response_model.model_validate(response.parsed)
        if response.text:
            return response_model.model_validate_json(response.text)
    except ValidationError as error:
        raise GeminiResponseError("Gemini returned an invalid response format.") from error
    except Exception as error:
        # Import locally to keep this utility focused and prevent circular imports.
        from services.gemini_service import GeminiConfigurationError

        if isinstance(error, GeminiConfigurationError):
            raise
        raise GeminiResponseError("Gemini could not generate a response.") from error
    raise GeminiResponseError("Gemini returned an empty response.")
