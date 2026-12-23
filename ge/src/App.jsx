import { useState } from 'react'
import './App.css'
import { ImageTool, LessonTool, LocalTool, VideoTool, VivaTool } from './Tools.jsx'


const tools = [
  { id: 'lesson', icon: '✳', number: '01', title: 'Learn a topic', copy: 'Clear explanations, examples, and key takeaways.' },
  { id: 'viva', icon: '◉', number: '02', title: 'Practise a viva', copy: 'Build confidence with questions and thoughtful feedback.' },
  { id: 'image', icon: '▧', number: '03', title: 'Ask about an image', copy: 'Turn a diagram or study note into a walkthrough.' },
  { id: 'video', icon: '▷', number: '04', title: 'Make a video quiz', copy: 'Check what you understood from a study video.' },
  { id: 'local', icon: '⌘', number: '05', title: 'Explore a tiny model', copy: 'See how a small language model predicts text.' },
]


const toolComponents = {
  lesson: LessonTool,
  viva: VivaTool,
  image: ImageTool,
  video: VideoTool,
  local: LocalTool,
}

function App() {
  const [activeTool, setActiveTool] = useState('')

  function openTool(id) {
    setActiveTool(id)
    window.setTimeout(() => {
      document.getElementById('tool-workspace')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 30)
  }

  const ActiveTool = toolComponents[activeTool]

  return (
    <main>
      <section className="hero" id="top">
        <div className="hero-window" aria-hidden="true" />
        <div className="hero-grain" aria-hidden="true" />
        <header className="site-header">
          <a className="wordmark" href="#top" aria-label="AI Tutor home">
            <span className="wordmark-mark">✳</span>
            <span>AI Tutor<span className="wordmark-period">.</span></span>
          </a>
          <nav className="site-nav" aria-label="Main navigation">
            <a href="#study-tools">Study tools</a>
            <a href="#about">Our approach</a>
          </nav>
          <button className="header-cta" onClick={() => openTool('lesson')}>Start learning <span>↗</span></button>
        </header>

        <div className="hero-content">
          <div className="hero-intro">
            <span className="hero-overline"><span className="overline-dot" /> YOUR OWN SPACE TO LEARN</span>
            <h1>Big ideas,<br />made <em>understandable.</em></h1>
            <p>A little guidance can change the way a subject feels. Start with a question, and go at your own pace.</p>
            <button className="hero-button" onClick={() => openTool('lesson')}>Explore a topic <span>↗</span></button>
          </div>

          <article className="glass-card" aria-label="A note from your AI tutor">
            <span className="glass-label">A NOTE FOR YOUR NEXT STUDY SESSION</span>
            <span className="quote-mark" aria-hidden="true">“</span>
            <blockquote>You don&apos;t have to know it all yet. You only have to be curious enough to begin.</blockquote>
            <div className="glass-divider" />
            <div className="glass-footer">
              <div className="tutor-avatar">✳</div>
              <div className="glass-byline"><strong>Your AI Tutor</strong><span>Here for the next question</span></div>
              <span className="glass-heart" aria-hidden="true">✦</span>
            </div>
          </article>
        </div>

        <div className="hero-bottom">
          <span>LEARN AT YOUR OWN PACE</span>
          <a href="#study-tools" aria-label="Scroll to study tools">SCROLL TO EXPLORE <span>↓</span></a>
          <span>ONE QUESTION AT A TIME</span>
        </div>
      </section>

      <section className="study-section" id="study-tools">
        <div className="section-heading">
          <div>
            <span className="section-eyebrow">YOUR STUDY SPACE</span>
            <h2>What would you like to work on?</h2>
          </div>
          <p>Choose a path. You can always take it one small step at a time.</p>
        </div>

        <div className="tool-grid">
          {tools.map((tool) => (
            <button className={`tool-card ${activeTool === tool.id ? 'tool-card-active' : ''}`} key={tool.id} onClick={() => openTool(tool.id)}>
              <span className={`tool-icon tool-icon-${tool.id}`}>{tool.icon}</span>
              <span className="tool-number">{tool.number}</span>
              <strong>{tool.title}</strong>
              <span className="tool-copy">{tool.copy}</span>
              <span className="tool-link">{tool.id === 'local' ? 'Open the lab' : 'Get started'} <span>↗</span></span>
            </button>
          ))}
        </div>

        <div className="workspace-anchor" id="tool-workspace">
          {ActiveTool ? <ActiveTool /> : (
            <div className="workspace-placeholder">
              <span className="placeholder-star">✳</span>
              <div><strong>Your study space is ready when you are.</strong><p>Pick one of the tools above to begin.</p></div>
            </div>
          )}
        </div>
      </section>

      <section className="approach-section" id="about">
        <div className="approach-mark">✳</div>
        <div>
          <span className="section-eyebrow">A GENTLER WAY TO LEARN</span>
          <h2>Progress isn&apos;t about<br />getting it right first time.</h2>
        </div>
        <p>Ask questions, explore ideas, and practise without pressure. Your learning journey belongs to you.</p>
      </section>

      <footer className="site-footer">
        <a className="wordmark footer-wordmark" href="#top"><span className="wordmark-mark">✳</span><span>AI Tutor<span className="wordmark-period">.</span></span></a>
        <span>One question at a time.</span>
        <a href="#top">Back to top ↑</a>
      </footer>
    </main>
  )
}

export default App
