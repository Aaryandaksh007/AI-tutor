from google.genai import types

from config import settings
from schemas import ImageExplanationOutput
from services.gemini_service import GeminiConfigurationError, get_client
from services.prompt_service import GeminiResponseError, render_prompt


def generate_image_explanation(
    image_bytes: bytes,
    mime_type: str,
    student_level: str,
    question: str,
) -> ImageExplanationOutput:
    final_prompt = render_prompt(
        "image_prompt.txt",
        student_level=student_level,
        question=question,
    )
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )
    try:
        response = get_client().models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[final_prompt, image_part],
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=ImageExplanationOutput,
            ),
        )
        if response.parsed is not None:
            return ImageExplanationOutput.model_validate(response.parsed)
        if response.text:
            return ImageExplanationOutput.model_validate_json(response.text)
    except GeminiConfigurationError:
        raise
    except Exception as error:
        raise GeminiResponseError("Gemini could not explain the image.") from error
    raise GeminiResponseError("Gemini returned an empty image explanation.")
