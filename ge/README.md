# AI Tutor frontend

The React client for the AI Tutor project. Its warm, glass-card visual language
is inspired by the supplied video reference; the app uses original study content
and does not include the reference video's branding or footage.

## Start the backend

From this directory, run the FastAPI service in a separate terminal:

```powershell
Set-Location ..\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Configure `GEMINI_API_KEY` in `backend/.env` for generated lessons, viva
feedback, image explanations, and video quizzes. The TinyStories lab also
requires the optional PyTorch dependency; its status appears in the app.

## Start the React app

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

The default API URL is `http://localhost:8000`. Set `VITE_API_BASE_URL` in
`.env` if the backend uses a different URL. Run `npm run build` and
`npm run lint` to verify the client.
