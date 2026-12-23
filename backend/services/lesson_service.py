from schemas import LessonRequest, LessonResponse, VivaQuestionRequest, VivaQuestionResponse
from services.prompt_service import generate_structured_content, render_prompt


def generate_lesson(request: LessonRequest) -> LessonResponse:
    prompt = render_prompt("lesson_prompt.txt", topic=request.topic.strip(), level=request.level)
    return generate_structured_content(prompt=prompt, response_model=LessonResponse)


def generate_viva_questions(request: VivaQuestionRequest) -> VivaQuestionResponse:
    prompt = render_prompt("viva_question_prompt.txt",
        topic=request.topic.strip(),
        level=request.level,
        question_count=request.question_count,
    )
    return generate_structured_content(prompt=prompt, response_model=VivaQuestionResponse)
