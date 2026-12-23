from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from schemas import VivaEvaluation, VivaEvaluationRequest, VivaQuestionRequest, VivaQuestionResponse
from services.gemini_service import GeminiConfigurationError
from services.prompt_service import GeminiResponseError
from services.viva_service import evaluate_viva_answer, evaluate_viva_audio, generate_viva_questions


router = APIRouter(prefix="/api/viva", tags=["Viva through Audio"])
MAX_AUDIO_SIZE = 10 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {
    "audio/mpeg", "audio/wav", "audio/x-wav", "audio/mp4", "audio/aac",
    "audio/ogg", "audio/webm", "audio/m4a", "audio/x-m4a",
}
MIME_TYPES_BY_EXTENSION = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
}


def _translate_error(error: Exception) -> HTTPException:
    if isinstance(error, GeminiConfigurationError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI tutoring is not configured. Set GEMINI_API_KEY on the server.",
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="The AI tutor could not complete the request. Please try again.",
    )


@router.post("/questions", response_model=VivaQuestionResponse)
async def create_viva_questions(request: VivaQuestionRequest) -> VivaQuestionResponse:
    try:
        return await run_in_threadpool(generate_viva_questions, request)
    except (GeminiConfigurationError, GeminiResponseError) as error:
        raise _translate_error(error) from error


@router.post("/evaluate", response_model=VivaEvaluation)
async def evaluate_answer(request: VivaEvaluationRequest) -> VivaEvaluation:
    try:
        return await run_in_threadpool(evaluate_viva_answer, request)
    except (GeminiConfigurationError, GeminiResponseError) as error:
        raise _translate_error(error) from error


@router.post("/evaluate-audio", response_model=VivaEvaluation)
async def evaluate_audio_answer(
    audio: UploadFile = File(..., description="Student answer as an audio recording"),
    topic: str = Form(..., min_length=1, max_length=200),
    question: str = Form(..., min_length=1, max_length=1_000),
    level: Literal["beginner", "intermediate", "advanced"] = Form("beginner"),
) -> VivaEvaluation:
    """Accept a spoken answer, transcribe it, and return viva feedback."""
    extension = Path(audio.filename or "").suffix.lower()
    mime_type = MIME_TYPES_BY_EXTENSION.get(extension, audio.content_type)
    if audio.content_type not in ALLOWED_AUDIO_TYPES and extension not in MIME_TYPES_BY_EXTENSION:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only MP3, WAV, M4A, AAC, OGG, and WEBM audio files are allowed.",
        )

    audio_bytes = await audio.read(MAX_AUDIO_SIZE + 1)
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio is empty.")
    if len(audio_bytes) > MAX_AUDIO_SIZE:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Audio size must not exceed 10 MB.")

    try:
        return await run_in_threadpool(
            evaluate_viva_audio,
            topic=topic,
            level=level,
            question=question,
            audio_bytes=audio_bytes,
            mime_type=mime_type,
        )
    except (GeminiConfigurationError, GeminiResponseError) as error:
        raise _translate_error(error) from error





