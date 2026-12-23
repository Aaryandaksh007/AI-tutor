from schemas import (
    VivaEvaluation,
    VivaEvaluationRequest,
    VivaQuestionRequest,
    VivaQuestionResponse,
)
from services.prompt_service import generate_structured_content, render_prompt


def generate_viva_questions(request: VivaQuestionRequest) -> VivaQuestionResponse:
    prompt = render_prompt(
        "viva_question_prompt.txt",
        topic=request.topic.strip(),
        level=request.level,
        question_count=request.question_count,
    )
    return generate_structured_content(prompt=prompt, response_model=VivaQuestionResponse)


def evaluate_viva_answer(request: VivaEvaluationRequest) -> VivaEvaluation:
    prompt = render_prompt(
        "viva_prompt.txt",
        topic=request.topic.strip(),
        level=request.level,
        question=request.question.strip(),
        student_answer=request.student_answer.strip(),
    )
    return generate_structured_content(prompt=prompt, response_model=VivaEvaluation)
from google.genai import types



def evaluate_viva_audio(
    *, topic: str, level: str, question: str, audio_bytes: bytes, mime_type: str
) -> VivaEvaluation:
    """Transcribe and evaluate a student's spoken answer in one Gemini call."""
    prompt = render_prompt(
        "viva_audio_prompt.txt",
        topic=topic.strip(),
        level=level,
        question=question.strip(),
    )
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
    return generate_structured_content(
        prompt=prompt,
        response_model=VivaEvaluation,
        media_part=audio_part,
    )
