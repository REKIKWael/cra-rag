import { useEffect, useState } from 'react'
import {
  ask,
  getHealth,
  saveExchange,
  sendFeedback,
  type AskResponse,
  type Feedback,
  type Health,
  type Section,
} from './api'
import logoUrl from './assets/rek-tech-logo.png'
import markUrl from './assets/rek-tech-mark.png'

// Trois questions du jeu de référence, pour essayer sans rien taper
const EXAMPLES = [
  'Dans quel délai signaler une vulnérabilité activement exploitée ?',
  'Un gestionnaire de mots de passe peut-il se contenter d’une auto-évaluation ?',
  'Quels équipements radio sont concernés par l’acte délégué RED ?',
]

// Les deux textes du corpus : le préfixe des identifiants et le nom affiché
const TEXTS: Record<string, string> = { cra: 'CRA', 'red-da': 'RED' }

// Les mots qui remplacent art_, anx_ et rct_, dans la langue de la réponse
const LABELS: Record<string, [string, string, string]> = {
  fr: ['art.', 'annexe', 'considérant'],
  en: ['Art.', 'Annex', 'recital'],
}

// En français, « ? », « ! », « : » et « ; » ne doivent pas partir seuls à la ligne
function keepPunctuation(text: string): string {
  return text.replace(/ ([?!:;])/g, '\u00a0$1')
}

function textOf(id: string): string {
  return id.slice(0, id.indexOf(':'))
}

function textName(id: string): string {
  const prefix = textOf(id)
  return TEXTS[prefix] ?? prefix.toUpperCase()
}

// "cra:art_14, paragraphe 2a" devient "CRA art. 14, paragraphe 2a"
function formatCitation(raw: string, lang: string): string {
  const [article, annex, recital] = LABELS[lang] ?? LABELS.fr
  const rest = raw
    .slice(raw.indexOf(':') + 1)
    .replace(/^art_(\w+)/, `${article} $1`)
    .replace(/^anx_(\w+)/, `${annex} $1`)
    .replace(/^rct_(\w+)/, `${recital} $1`)
  return `${textName(raw)} ${rest}`
}

function AnswerText({ text, lang }: { text: string; lang: string }) {
  const parts = text.split(/(\[[a-z-]+:[^\]]+\])/)
  return (
    <p className="answer-text">
      {parts.map((part, index) => {
        if (!/^\[[a-z-]+:/.test(part)) return keepPunctuation(part)
        const raw = part.slice(1, -1)
        return (
          <span key={index} className={`cite cite-${textOf(raw)}`}>
            {formatCitation(raw, lang)}
          </span>
        )
      })}
    </p>
  )
}

function SourceList({ sections }: { sections: Section[] }) {
  return (
    <ul className="source-list">
      {sections.map((s) => (
        <li key={s.id}>
          <span className={`badge badge-${textOf(s.id)}`}>{textName(s.id)}</span>
          <a href={s.url} target="_blank" rel="noreferrer">
            {s.name}
          </a>
        </li>
      ))}
    </ul>
  )
}

function Status({ health, failed }: { health: Health | null; failed: boolean }) {
  if (failed) return <p className="status status-down">API injoignable : lancez cra-rag serve</p>
  if (!health) return <p className="status">Connexion à l’API…</p>
  if (health.ollama !== 'up') {
    return <p className="status status-warn">Ollama est arrêté : pas de réponses possibles</p>
  }
  return (
    <p className="status status-up">
      Prêt, {health.sections} sections, {health.chat_model}
    </p>
  )
}

function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [healthFailed, setHealthFailed] = useState(false)
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<AskResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [exchangeId, setExchangeId] = useState<number | null>(null)
  const [feedback, setFeedback] = useState<Feedback>('')

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealthFailed(true))
  }, [])

  async function send(text: string) {
    const asked = text.trim()
    if (asked.length < 3) return
    setLoading(true)
    setError('')
    setResult(null)
    setExchangeId(null)
    setFeedback('')
    try {
      const answer = await ask(asked)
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

  function tryExample(example: string) {
    setQuestion(example)
    void send(example)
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

  const cited = new Set(result?.citations.map((s) => s.id))
  const otherSources = result?.sources.filter((s) => !cited.has(s.id)) ?? []

  return (
    <>
      <header className="masthead">
        <div className="masthead-inner">
          <div className="brand">
            <img src={markUrl} alt="" className="mark" width={48} height={48} />
            <div>
              <h1>cra-rag</h1>
              <p className="byline">par REK TECH</p>
            </div>
            <Status health={health} failed={healthFailed} />
          </div>
          <p className="lede">
            Les obligations du Cyber Resilience Act et de l’acte délégué RED, avec l’article
            exact à l’appui.
          </p>

          <form
            className="ask"
            onSubmit={(event) => {
              event.preventDefault()
              void send(question)
            }}
          >
            <label htmlFor="question" className="visually-hidden">
              Votre question
            </label>
            <input
              id="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Votre question sur le CRA ou la RED"
            />
            <button type="submit" disabled={loading || question.trim().length < 3}>
              {loading ? 'Recherche…' : 'Demander'}
            </button>
          </form>

          <div className="examples">
            <span>Essayer :</span>
            {EXAMPLES.map((example) => (
              <button
                type="button"
                key={example}
                disabled={loading}
                onClick={() => tryExample(example)}
              >
                {keepPunctuation(example)}
              </button>
            ))}
          </div>
        </div>

        {/* La bande en bas du bandeau : la part de chaque texte dans le corpus
            (418 sections du CRA, 44 de l'acte délégué RED) */}
        <div className="corpus-band" aria-hidden="true">
          <span className="corpus-cra" />
          <span className="corpus-red" />
        </div>
      </header>

      <main className="page">
        {loading && (
          <div className="progress" role="status">
            <div className="progress-track" />
            <p>Recherche des articles, puis rédaction de la réponse : environ une minute.</p>
          </div>
        )}

        {error && (
          <p className="notice notice-error" role="alert">
            {error}
          </p>
        )}

        {!result && !loading && !error && (
          <p className="empty">
            Posez une question ou choisissez un exemple. Chaque réponse cite les articles du{' '}
            <strong className="text-cra">CRA</strong> ou de l’acte délégué{' '}
            <strong className="text-red">RED</strong> sur lesquels elle s’appuie.
          </p>
        )}

        {result && (
          <article className={result.refusal ? 'answer answer-refusal' : 'answer'}>
            <h2>{keepPunctuation(result.question)}</h2>
            <AnswerText text={result.answer} lang={result.lang} />

            {result.unsupported_citations.length > 0 && (
              <p className="notice notice-warn">
                Citations absentes des passages fournis, à vérifier :{' '}
                {result.unsupported_citations.join(', ')}
              </p>
            )}

            {result.citations.length > 0 && (
              <section>
                <h3>Articles cités</h3>
                <SourceList sections={result.citations} />
              </section>
            )}

            {otherSources.length > 0 && (
              <details>
                <summary>Autres passages consultés ({otherSources.length})</summary>
                <SourceList sections={otherSources} />
              </details>
            )}

            {exchangeId !== null && (
              <div className="feedback">
                <span>Cette réponse est-elle juste&nbsp;?</span>
                <div className="feedback-actions">
                  <button
                    type="button"
                    className={feedback === 'good' ? 'good chosen' : 'good'}
                    onClick={() => void rate('good')}
                  >
                    Oui
                  </button>
                  <button
                    type="button"
                    className={feedback === 'bad' ? 'bad chosen' : 'bad'}
                    onClick={() => void rate('bad')}
                  >
                    Non
                  </button>
                  {feedback && <span className="saved">Avis enregistré</span>}
                </div>
              </div>
            )}

            <p className="meta">
              {result.route === 'about'
                ? 'Présentation fixe, sans appel au modèle.'
                : `Rédigé par ${result.model} en ${result.timings.output_seconds.toFixed(0)} s, recherche ${result.method}.`}
            </p>
          </article>
        )}
      </main>

      <footer className="site-footer">
        <img src={logoUrl} alt="REK TECH, conseil informatique" width={280} height={89} />
        <p>
          cra-rag cite les textes du CRA et de l’acte délégué RED publiés par l’Office des
          publications de l’Union européenne. Ses réponses aident à s’orienter, elles ne
          remplacent pas un avis juridique.
        </p>
      </footer>
    </>
  )
}

export default App
