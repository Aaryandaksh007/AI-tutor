from google.genai import types

from config import settings
from schemas import VideoQuizOutput
from services.gemini_service import GeminiConfigurationError, get_client
from services.prompt_service import GeminiResponseError, render_prompt


def generate_video_quiz(
    video_bytes: bytes,
    mime_type: str,
    subject: str,
    topic: str,
    student_level: str,
) -> VideoQuizOutput:
    final_prompt = render_prompt(
        "video_quiz_prompt.txt",
        subject=subject,
        topic=topic,
        student_level=student_level,
    )
    video_part = types.Part.from_bytes(
        data=video_bytes,
        mime_type=mime_type,
    )

    try:
        response = get_client().models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[final_prompt, video_part],
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=VideoQuizOutput,
            ),
        )
        if response.parsed is not None:
            return VideoQuizOutput.model_validate(response.parsed)
        if response.text:
            return VideoQuizOutput.model_validate_json(response.text)
    except GeminiConfigurationError:
        raise
    except Exception as error:
        raise GeminiResponseError("Gemini could not generate the video quiz.") from error

    raise GeminiResponseError("Gemini returned an empty video quiz.")