// Les mêmes formes que les classes Health, Section et AskResponse dans api.py
export type Health = {
  status: string
  version: string
  sections: number
  methods: string[]
  chat_model: string
  ollama: string
}

export type Section = {
  id: string
  name: string
  url: string
}

export type AskResponse = {
  question: string
  lang: string
  method: string
  model: string
  answer: string
  refusal: boolean
  citations: Section[]
  unsupported_citations: string[]
  sources: Section[]
  timings: { output_tokens: number; output_seconds: number }
  route: string
}

export async function getHealth(): Promise<Health> {
  const response = await fetch('/api/health')
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json()
}

export async function ask(question: string): Promise<AskResponse> {
  const response = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : `HTTP ${response.status}`
    throw new Error(detail)
  }
  return response.json()
}

export type Feedback = '' | 'good' | 'bad'

const JSON_HEADERS = { 'Content-Type': 'application/json' }

// Enregistre l'échange dans Django et renvoie son numéro
export async function saveExchange(result: AskResponse): Promise<number> {
  const response = await fetch('/backoffice/api/exchanges/', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({
      question: result.question,
      answer: result.answer,
      lang: result.lang,
      method: result.method,
      chat_model: result.model,
      refusal: result.refusal,
      citations: result.citations.map((section) => section.id),
      seconds: result.timings.output_seconds,
    }),
  })
  if (!response.ok) throw new Error(`Historique : HTTP ${response.status}`)
  const saved = await response.json()
  return saved.id
}

export async function sendFeedback(id: number, feedback: Feedback): Promise<void> {
  const response = await fetch(`/backoffice/api/exchanges/${id}/`, {
    method: 'PATCH',
    headers: JSON_HEADERS,
    body: JSON.stringify({ feedback }),
  })
  if (!response.ok) throw new Error(`Avis : HTTP ${response.status}`)
}
