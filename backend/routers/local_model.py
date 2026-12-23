from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from schemas import LocalGenerationRequest, LocalGenerationResponse, LocalModelStatus
from services.local_model_service import (
    LocalModelUnavailable,
    UnsupportedPromptCharacters,
    generate_local_text,
    get_local_model_status,
)


router = APIRouter(prefix="/api/local-model", tags=["Experimental local model"])


@router.get("/status", response_model=LocalModelStatus)
async def local_model_status() -> LocalModelStatus:
    return get_local_model_status()


@router.post("/generate", response_model=LocalGenerationResponse)
async def generate_text(request: LocalGenerationRequest) -> LocalGenerationResponse:
    try:
        return await run_in_threadpool(generate_local_text, request)
    except UnsupportedPromptCharacters as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except LocalModelUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
