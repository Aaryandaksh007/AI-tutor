from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from schemas import VideoQuizOutput
from services.gemini_service import GeminiConfigurationError
from services.prompt_service import GeminiResponseError
from services.video_quiz_service import generate_video_quiz


router = APIRouter(prefix="/api/video-quiz", tags=["Video Quiz"])

MAX_VIDEO_SIZE = 50 * 1024 * 1024
ALLOWED_VIDEO_TYPES = {
    "video/mp4",
    "video/mpeg",
    "video/quicktime",
    "video/x-msvideo",
    "video/webm",
}
MIME_TYPES_BY_EXTENSION = {
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
}


@router.post("/generate", response_model=VideoQuizOutput)
async def create_video_quiz(
    video: UploadFile = File(...),
    subject: str = Form(..., min_length=1, max_length=200),
    topic: str = Form(..., min_length=1, max_length=200),
    student_level: Literal["beginner", "intermediate", "advanced"] = Form("beginner"),
) -> VideoQuizOutput:
    extension = Path(video.filename or "").suffix.lower()
    mime_type = MIME_TYPES_BY_EXTENSION.get(extension, video.content_type)

    if video.content_type not in ALLOWED_VIDEO_TYPES and extension not in MIME_TYPES_BY_EXTENSION:
        raise HTTPException(
            status_code=400,
            detail="Only MP4, MPEG, MOV, AVI, and WEBM videos are allowed.",
        )

    video_bytes = await video.read(MAX_VIDEO_SIZE + 1)
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(video_bytes) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Video size must not exceed 50 MB.",
        )

    try:
        return await run_in_threadpool(
            generate_video_quiz,
            video_bytes,
            mime_type,
            subject.strip(),
            topic.strip(),
            student_level,
        )
    except GeminiConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI tutoring is not configured. Set GEMINI_API_KEY on the server.",
        ) from error
    except GeminiResponseError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI tutor could not generate the video quiz. Please try again.",
        ) from error