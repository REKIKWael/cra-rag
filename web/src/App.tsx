import { useState } from 'react'
import { ask, saveExchange, sendFeedback, type AskResponse, type Feedback, type Section } from './api'

// Découpe la réponse pour afficher [cra:art_14, ...] comme une étiquette
function AnswerText({ text }: { text: string }) {
  const parts = text.split(/(\[[a-z-]+:[^\]]+\])/)
  return (
    <p className="answer-text">
      {parts.map((part, index) =>
        /^\[[a-z-]+:/.test(part) ? (
          <span key={index} className="cite">
            {part.slice(1, -1)}
          </span>
        ) : (
          part
        ),
      )}
    </p>
  )
}

function SectionList({ title, sections }: { title: string; sections: Section[] }) {
  if (sections.length === 0) return null
  return (
    <section className="sources">
      <h2>{title}</h2>
      <ul>
        {sections.map((s) => (
          <li key={s.id}>
            <a href={s.url} target="_blank" rel="noreferrer">
              {s.name}
            </a>
          </li>
        ))}
      </ul>
    </section>
  )
}

function App() {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<AskResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [exchangeId, setExchangeId] = useState<number | null>(null)
  const [feedback, setFeedback] = useState<Feedback>('')

    async function send() {
    setLoading(true)
    setError('')
    setResult(null)
    setExchangeId(null)
    setFeedback('')
    try {
      const answer = await ask(question)
      setResult(answer)
      // La réponse s'affiche même si l'historique est indisponible
      saveExchange(answer)
        .then(setExchangeId)
        .catch(() => setExchangeId(null))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  async function rate(value: Feedback) {
    if (exchangeId === null) return
    try {
      await sendFeedback(exchangeId, value)
      setFeedback(value)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  return (
    <main className="page">
      <h1>cra-rag</h1>
      <p className="tagline">
        Questions sur le Cyber Resilience Act et l'acte délégué RED, avec les articles cités.
      </p>

      <form
        className="ask"
        onSubmit={(event) => {
          event.preventDefault()
          void send()
        }}
      >
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Votre question sur le CRA ou la RED"
        />
        <button type="submit" disabled={loading || question.trim().length < 3}>
          Demander
        </button>
      </form>

      {loading && <p className="status">Recherche et rédaction en cours, environ une minute...</p>}
      {error && <p className="status error">Erreur : {error}</p>}

      {result && (
        <article className="answer">
          <AnswerText text={result.answer} />
          {result.unsupported_citations.length > 0 && (
            <p className="error">
              Attention, citations non vérifiées : {result.unsupported_citations.join(', ')}
            </p>
          )}
          <SectionList title="Articles cités" sections={result.citations} />
          <SectionList title="Sources données au modèle" sections={result.sources} />
		  {exchangeId !== null && (
            <div className="feedback">
              <span>Cette réponse est-elle bonne ?</span>
              <button
                type="button"
                className={feedback === 'good' ? 'chosen' : ''}
                onClick={() => void rate('good')}
              >
                Oui
              </button>
              <button
                type="button"
                className={feedback === 'bad' ? 'chosen' : ''}
                onClick={() => void rate('bad')}
              >
                Non
              </button>
            </div>
          )}
          <p className="meta">
            {result.model} · recherche {result.method} · {result.timings.output_seconds.toFixed(0)} s
          </p>
        </article>
      )}
    </main>
  )
}

export default App