from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.image import router as image_router
from routers.local_model import router as local_model_router
from routers.lessons import router as lessons_router
from routers.video_quiz import router as video_quiz_router
from routers.viva import router as viva_router


app = FastAPI(
    title="AI Tutor API",
    version="1.0.0",
    description="Generate lessons, viva questions, and explanations of educational images.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(lessons_router)
app.include_router(viva_router)
app.include_router(image_router)
app.include_router(video_quiz_router)
app.include_router(local_model_router)


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
