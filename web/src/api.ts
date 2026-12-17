// Les mêmes formes que les classes Section et AskResponse dans api.py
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