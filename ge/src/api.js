const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options)
  } catch {
    throw new Error('The tutor API is not reachable. Check that the backend is running.')
  }

  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = payload?.detail
    throw new Error(typeof detail === 'string' ? detail : 'The request could not be completed. Please try again.')
  }
  return payload
}

function postJson(path, body) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export const tutorApi = {
  createLesson: (body) => postJson('/api/lessons', body),
  createVivaQuestions: (body) => postJson('/api/viva/questions', body),
  evaluateViva: (body) => postJson('/api/viva/evaluate', body),
  evaluateVivaAudio: (body) => request('/api/viva/evaluate-audio', { method: 'POST', body }),
  explainImage: (body) => request('/api/images/explain', { method: 'POST', body }),
  generateVideoQuiz: (body) => request('/api/video-quiz/generate', { method: 'POST', body }),
  localModelStatus: () => request('/api/local-model/status'),
  generateLocalText: (body) => postJson('/api/local-model/generate', body),
}
