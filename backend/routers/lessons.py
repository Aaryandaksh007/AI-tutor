from fastapi import APIRouter, HTTPException, status
from starlette.concurrency import run_in_threadpool

from schemas import LessonRequest, LessonResponse
from services.gemini_service import GeminiConfigurationError
from services.lesson_service import generate_lesson
from services.prompt_service import GeminiResponseError


router = APIRouter(prefix="/api", tags=["Tutor"])


def translate_gemini_error(error: Exception) -> HTTPException:
    if isinstance(error, GeminiConfigurationError):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI tutoring is not configured. Set GEMINI_API_KEY on the server.")
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="The AI tutor could not complete the request. Please try again.")


@router.post("/lessons", response_model=LessonResponse)
async def create_lesson(request: LessonRequest) -> LessonResponse:
    try:
        return await run_in_threadpool(generate_lesson, request)
    except (GeminiConfigurationError, GeminiResponseError) as error:
        raise translate_gemini_error(error) from error


