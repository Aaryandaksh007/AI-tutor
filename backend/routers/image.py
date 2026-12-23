from io import BytesIO
from typing import Literal

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from services.image_service import generate_image_explanation
from schemas import ImageExplanationOutput
from services.gemini_service import GeminiConfigurationError
from services.prompt_service import GeminiResponseError


router = APIRouter(
    prefix="/api/images",
    tags=["Image Explanation"],
)

MAX_IMAGE_SIZE = 5 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post(
    "/explain",
    response_model=ImageExplanationOutput,
)
async def explain_image(
    image: UploadFile = File(...),
    student_level: Literal["beginner", "intermediate", "advanced"] = Form("beginner"),
    question: str = Form("Explain this image", min_length=1, max_length=500),
) -> ImageExplanationOutput:
    if image.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are allowed",
        )

    image_bytes = await image.read(MAX_IMAGE_SIZE + 1)
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB",
        )

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty",
        )

    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            uploaded_image.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The upload is not a valid image")

    try:
        return await run_in_threadpool(generate_image_explanation, image_bytes, image.content_type, student_level, question)
    except GeminiConfigurationError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI tutoring is not configured. Set GEMINI_API_KEY on the server.") from error
    except GeminiResponseError as error:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="The AI tutor could not explain the image. Please try again.") from error
