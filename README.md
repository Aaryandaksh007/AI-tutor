# AI Tutor

AI Tutor is a browser-based study workspace backed by a FastAPI service. Gemini
provides the lesson, viva, image-explanation, and video-quiz features. A separate
optional TinyStories lab exposes the small character model from the
`2500031465-Gen-AI` experiments as a text-generation demo.

## Features

- Levelled lessons with examples and key takeaways.
- Viva question generation, written-answer feedback, and audio-answer feedback.
- Step-by-step explanations for uploaded study images.
- Five-question quizzes generated from uploaded videos.
- An experimental TinyStories character model with adjustable output length and
  sampling temperature.

The TinyStories model is intentionally labelled experimental. It is a small
character-level model trained on stories, not a general-purpose tutor or a
reliable source of facts. It is bundled as an optional feature and does not
replace Gemini.

## Run locally

### Backend

From the project root, create and activate a Python environment, then install
the backend dependencies:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `backend/.env`, then start the API:

```powershell
uvicorn main:app --reload
```

The API and interactive OpenAPI docs are available at `http://localhost:8000`
and `http://localhost:8000/docs`.

Run the backend route tests from the `backend` directory with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

To enable the optional local-model lab, install its extra dependency in the
same backend environment:

```powershell
pip install -r requirements-local-model.txt
```

The included checkpoint is at
`backend/model_training/checkpoints/tinystories_transformer.pt`. Set
`LOCAL_MODEL_CHECKPOINT` to use a different compatible checkpoint. The status
endpoint reports if PyTorch or the checkpoint is unavailable.

### Connect your React app

Use your React application as the client for this API. Set its API base URL to
`http://localhost:8000` (or `http://127.0.0.1:8000` when using that hostname).
For local development, the backend allows requests from ports 3000 and 5173 on
`localhost` and `127.0.0.1`.

## API overview

- `POST /api/lessons`
- `POST /api/viva/questions`
- `POST /api/viva/evaluate`
- `POST /api/viva/evaluate-audio`
- `POST /api/images/explain`
- `POST /api/video-quiz/generate`
- `GET /api/local-model/status`
- `POST /api/local-model/generate`

The current backend has no account system or persistent learner history; this
app keeps generated results in the active browser page only.
