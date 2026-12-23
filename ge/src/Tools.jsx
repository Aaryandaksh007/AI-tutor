import { useEffect, useState } from 'react'
import { tutorApi } from './api.js'

const levels = ['beginner', 'intermediate', 'advanced']

function PageIntro({ eyebrow, title, description }) {
  return <div className="workspace-heading"><span className="section-eyebrow">{eyebrow}</span><h2>{title}</h2><p>{description}</p></div>
}

function LevelField({ value, onChange }) {
  return (
    <label className="field">
      <span>Learning level</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {levels.map((level) => <option value={level} key={level}>{level[0].toUpperCase() + level.slice(1)}</option>)}
      </select>
    </label>
  )
}

function ErrorNotice({ error }) {
  return error ? <p className="error-notice" role="alert">{error}</p> : null
}

function Submit({ loading, children, disabled = false }) {
  return <button className="submit-button" type="submit" disabled={loading || disabled}>{loading ? 'Working on it…' : children} <span aria-hidden="true">{loading ? '· · ·' : '↗'}</span></button>
}

function ToolLayout({ intro, form, children }) {
  return (
    <section className="tool-workspace">
      <PageIntro {...intro} />
      <div className="tool-layout"><div className="form-card">{form}</div><div className="output-column">{children}</div></div>
    </section>
  )
}

function EmptyOutput({ title, copy }) {
  return <div className="output-empty"><span className="output-spark">✳</span><span className="section-eyebrow">YOUR NEXT AHA MOMENT</span><strong>{title}</strong><p>{copy}</p></div>
}

function ResultList({ title, items, ordered = false }) {
  const List = ordered ? 'ol' : 'ul'
  return items?.length ? <div className="result-list"><h4>{title}</h4><List>{items.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</List></div> : null
}

function ResultCard({ eyebrow, title, children }) {
  return <article className="result-card"><span className="section-eyebrow">{eyebrow}</span><h3>{title}</h3>{children}</article>
}

export function LessonTool() {
  const [topic, setTopic] = useState('')
  const [level, setLevel] = useState('beginner')
  const [lesson, setLesson] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function submit(event) {
    event.preventDefault()
    setLoading(true); setError('')
    try { setLesson(await tutorApi.createLesson({ topic: topic.trim(), level })) }
    catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  return (
    <ToolLayout
      intro={{ eyebrow: 'LEARN SOMETHING NEW', title: 'Let’s make it click.', description: 'Tell your tutor what you’re studying. Get a focused explanation with examples and takeaways.' }}
      form={<form onSubmit={submit}><span className="form-eyebrow">BUILD A LESSON</span><label className="field"><span>What topic are you learning?</span><input value={topic} onChange={(event) => setTopic(event.target.value)} placeholder="e.g. Photosynthesis, fractions…" maxLength={200} required /></label><LevelField value={level} onChange={setLevel} /><ErrorNotice error={error} /><Submit loading={loading} disabled={!topic.trim()}>Create my lesson</Submit></form>}
    >
      {lesson ? <ResultCard eyebrow={`${lesson.level} lesson`} title={lesson.title}><p className="result-topic">{lesson.topic}</p><p className="result-copy">{lesson.explanation}</p><ResultList title="A helpful example" items={lesson.examples} /><ResultList title="Keep in mind" items={lesson.key_points} /></ResultCard> : <EmptyOutput title="Your lesson will appear here" copy="Choose a topic and learning level to get started." />}
    </ToolLayout>
  )
}

function Evaluation({ result }) {
  return (
    <ResultCard eyebrow="YOUR FEEDBACK" title={`${result.score} / 10 — a good step forward.`}>
      <p className="result-copy">{result.feedback}</p>
      <ResultList title="What you did well" items={result.strengths} />
      <ResultList title="Try next time" items={result.improvements} />
      <div className="answer-note"><strong>A useful answer could include</strong><p>{result.correct_answer}</p></div>
      <p className="result-copy"><strong>Next step:</strong> {result.next_step}</p>
    </ResultCard>
  )
}

export function VivaTool() {
  const [topic, setTopic] = useState('')
  const [level, setLevel] = useState('beginner')
  const [questions, setQuestions] = useState([])
  const [selected, setSelected] = useState(0)
  const [answer, setAnswer] = useState('')
  const [audio, setAudio] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function createQuestions(event) {
    event.preventDefault(); setLoading(true); setError(''); setEvaluation(null)
    try {
      const result = await tutorApi.createVivaQuestions({ topic: topic.trim(), level, question_count: 5 })
      setQuestions(result.questions); setSelected(0); setAnswer(''); setAudio(null)
    } catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  async function evaluate(event) {
    event.preventDefault(); setLoading(true); setError(''); setEvaluation(null)
    const question = questions[selected]?.question
    try {
      if (audio) {
        const form = new FormData()
        form.append('audio', audio); form.append('topic', topic.trim()); form.append('question', question); form.append('level', level)
        setEvaluation(await tutorApi.evaluateVivaAudio(form))
      } else {
        setEvaluation(await tutorApi.evaluateViva({ topic: topic.trim(), level, question, student_answer: answer.trim() }))
      }
    } catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  const question = questions[selected]
  return (
    <ToolLayout
      intro={{ eyebrow: 'SAY IT, THEN KNOW IT', title: 'Practise with confidence.', description: 'Answer in writing or upload a recording. Your tutor will help you see what you know and what to try next.' }}
      form={<form onSubmit={createQuestions}><span className="form-eyebrow">SET UP PRACTICE</span><label className="field"><span>Topic</span><input value={topic} onChange={(event) => setTopic(event.target.value)} placeholder="e.g. The water cycle" maxLength={200} required /></label><LevelField value={level} onChange={setLevel} /><ErrorNotice error={error} /><Submit loading={loading} disabled={!topic.trim()}>Generate questions</Submit><p className="field-hint">Five questions, from foundations to reasoning.</p></form>}
    >
      {question ? (
        <div className="practice-stack">
          <article className="question-card"><div className="question-meta"><span className="section-eyebrow">QUESTION {selected + 1} OF {questions.length}</span><span className="difficulty">{question.difficulty}</span></div><h3>{question.question}</h3><div className="question-progress">{questions.map((item, index) => <button key={`${item.question}-${index}`} className={index === selected ? 'progress-active' : ''} aria-label={`Question ${index + 1}`} onClick={() => { setSelected(index); setEvaluation(null); setError('') }} />)}</div></article>
          <form className="answer-card" onSubmit={evaluate}><label className="field"><span>Your answer</span><textarea value={answer} onChange={(event) => { setAnswer(event.target.value); setAudio(null) }} placeholder="Explain it in your own words…" rows={4} maxLength={5000} required={!audio} /></label><label className="audio-input"><span>♫</span><span>{audio ? audio.name : 'Or add an audio answer'}</span><input type="file" accept="audio/*,.m4a,.mp3,.wav,.aac,.ogg,.webm" onChange={(event) => setAudio(event.target.files?.[0] || null)} /></label><ErrorNotice error={error} /><Submit loading={loading} disabled={!answer.trim() && !audio}>Get feedback</Submit></form>
          {evaluation && <Evaluation result={evaluation} />}
        </div>
      ) : <EmptyOutput title="Your questions are waiting" copy="Choose a topic and learning level to create a practice set." />}
    </ToolLayout>
  )
}

export function ImageTool() {
  const [image, setImage] = useState(null)
  const [question, setQuestion] = useState('Explain this image')
  const [level, setLevel] = useState('beginner')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function submit(event) {
    event.preventDefault()
    if (!image) return
    const form = new FormData()
    form.append('image', image); form.append('student_level', level); form.append('question', question.trim())
    setLoading(true); setError(''); setResult(null)
    try { setResult(await tutorApi.explainImage(form)) }
    catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  return (
    <ToolLayout
      intro={{ eyebrow: 'MAKE THE VISUAL MAKE SENSE', title: 'Let’s look closer.', description: 'Upload a diagram, chart, or study image and ask your tutor to walk you through it.' }}
      form={<form onSubmit={submit}><span className="form-eyebrow">YOUR STUDY IMAGE</span><label className="file-drop"><span className="file-icon">▧</span><strong>{image ? image.name : 'Choose an image to explore'}</strong><small>JPEG, PNG or WEBP · up to 5 MB</small><input type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => { setImage(event.target.files?.[0] || null); setResult(null) }} required={!image} /></label><label className="field"><span>What would you like to know?</span><input value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={500} required /></label><LevelField value={level} onChange={setLevel} /><ErrorNotice error={error} /><Submit loading={loading} disabled={!image}>Explain this image</Submit></form>}
    >
      {result ? <ResultCard eyebrow="A CLOSER LOOK" title={result.topic}><p className="result-copy">{result.image_overview}</p><ResultList title="What’s in the image" items={result.component_identification} /><ResultList title="Step by step" items={result.step_by_step_explanation} ordered /><ResultList title="Key takeaways" items={result.key_learning_points} /><div className="answer-note"><strong>In short</strong><p>{result.summary}</p></div></ResultCard> : <EmptyOutput title="Clarity, one detail at a time" copy="Your image walkthrough will appear here." />}
    </ToolLayout>
  )
}

export function VideoTool() {
  const [video, setVideo] = useState(null)
  const [subject, setSubject] = useState('')
  const [topic, setTopic] = useState('')
  const [level, setLevel] = useState('beginner')
  const [quiz, setQuiz] = useState(null)
  const [answers, setAnswers] = useState({})
  const [submitted, setSubmitted] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function submit(event) {
    event.preventDefault()
    if (!video) return
    const form = new FormData()
    form.append('video', video); form.append('subject', subject.trim()); form.append('topic', topic.trim()); form.append('student_level', level)
    setLoading(true); setError(''); setQuiz(null)
    try { setQuiz(await tutorApi.generateVideoQuiz(form)); setAnswers({}); setSubmitted(false) }
    catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  const score = quiz?.questions.reduce((total, item, index) => total + (answers[index] === item.correct_answer ? 1 : 0), 0) || 0
  return (
    <ToolLayout
      intro={{ eyebrow: 'WATCH, THINK, REMEMBER', title: 'Turn a video into a quiz.', description: 'Add a short study video and its topic. Your tutor will create five questions to check what stuck.' }}
      form={<form onSubmit={submit}><span className="form-eyebrow">BUILD YOUR QUIZ</span><label className="file-drop"><span className="file-icon">▷</span><strong>{video ? video.name : 'Choose a study video'}</strong><small>MP4, MPEG, MOV, AVI or WEBM · up to 50 MB</small><input type="file" accept="video/*,.mp4,.mpeg,.mpg,.mov,.avi,.webm" onChange={(event) => { setVideo(event.target.files?.[0] || null); setQuiz(null) }} required={!video} /></label><label className="field"><span>Subject</span><input value={subject} onChange={(event) => setSubject(event.target.value)} placeholder="e.g. Biology" maxLength={200} required /></label><label className="field"><span>Video topic</span><input value={topic} onChange={(event) => setTopic(event.target.value)} placeholder="e.g. Cell division" maxLength={200} required /></label><LevelField value={level} onChange={setLevel} /><ErrorNotice error={error} /><Submit loading={loading} disabled={!video || !subject.trim() || !topic.trim()}>Generate my quiz</Submit></form>}
    >
      {quiz ? <div className="quiz-stack"><ResultCard eyebrow="YOUR VIDEO QUIZ" title={quiz.topic}><p className="result-copy">{quiz.video_summary}</p>{submitted && <div className="quiz-score"><strong>{score} / {quiz.questions.length}</strong><span>{score === quiz.questions.length ? 'Perfect recall!' : 'Nice work. Review what you missed.'}</span></div>}</ResultCard>{quiz.questions.map((item, index) => <article className="quiz-card" key={`${index}-${item.question}`}><div className="question-meta"><span className="section-eyebrow">QUESTION {index + 1}</span><span className="difficulty">{item.difficulty}</span></div><h3>{item.question}</h3>{item.options.map((option, optionIndex) => { const letter = String.fromCharCode(65 + optionIndex); return <label className={`quiz-option ${answers[index] === letter ? 'quiz-option-selected' : ''} ${submitted && letter === item.correct_answer ? 'quiz-option-correct' : ''}`} key={letter}><input type="radio" name={`q-${index}`} checked={answers[index] === letter} disabled={submitted} onChange={() => setAnswers((current) => ({ ...current, [index]: letter }))} /><span>{letter}</span>{option}</label> })}{submitted && <p className="quiz-explanation">{item.explanation}</p>}</article>)}{!submitted && <button className="submit-button" disabled={Object.keys(answers).length !== quiz.questions.length} onClick={() => setSubmitted(true)}>Check my answers ↗</button>}</div> : <EmptyOutput title="Make watching active" copy="Your video summary and questions will appear here." />}
    </ToolLayout>
  )
}

export function LocalTool() {
  const [status, setStatus] = useState(null)
  const [prompt, setPrompt] = useState('Once upon a time, ')
  const [temperature, setTemperature] = useState(0.8)
  const [length, setLength] = useState(100)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let active = true
    tutorApi.localModelStatus().then((value) => { if (active) setStatus(value) }).catch((requestError) => { if (active) setStatus({ available: false, message: requestError.message }) })
    return () => { active = false }
  }, [])

  async function submit(event) {
    event.preventDefault(); setLoading(true); setError(''); setResult(null)
    try { setResult(await tutorApi.generateLocalText({ prompt, max_new_tokens: Number(length), temperature: Number(temperature) })) }
    catch (requestError) { setError(requestError.message) }
    finally { setLoading(false) }
  }

  return (
    <ToolLayout
      intro={{ eyebrow: 'THE EXPERIMENTAL CORNER', title: 'A tiny model, up close.', description: 'Explore the small character-level transformer from the Gen-AI experiments. It predicts text one character at a time.' }}
      form={<form onSubmit={submit}><span className="form-eyebrow">TRY TEXT GENERATION</span><label className="field"><span>Starting text</span><textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={4} maxLength={200} required /></label><label className="range-field"><span>New characters <strong>{length}</strong></span><input type="range" min="1" max="200" value={length} onChange={(event) => setLength(event.target.value)} /></label><label className="range-field"><span>Temperature <strong>{Number(temperature).toFixed(1)}</strong></span><input type="range" min="0" max="1.5" step="0.1" value={temperature} onChange={(event) => setTemperature(event.target.value)} /></label>{status && <p className={`model-status ${status.available ? 'model-ready' : ''}`}>{status.message}</p>}<ErrorNotice error={error} /><Submit loading={loading} disabled={!prompt.trim() || !status?.available}>Generate text</Submit><p className="field-hint">A TinyStories demo, not a general-purpose tutor.</p></form>}
    >
      {result ? <ResultCard eyebrow={`MODEL OUTPUT · ${result.device}`} title="What came next"><pre className="model-output">{result.generated_text}</pre><p className="field-hint">{result.tokens_generated} characters generated</p></ResultCard> : <EmptyOutput title="See what comes next" copy="The model continues your prompt using patterns it learned from TinyStories." />}
    </ToolLayout>
  )
}
