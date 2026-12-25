import type { ReactNode } from 'react'

const STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'has', 'was',
  'were', 'with', 'that', 'this', 'from', 'they', 'have', 'been', 'will', 'would',
  'could', 'should', 'what', 'when', 'where', 'which', 'who', 'whom', 'how', 'why',
  'does', 'did', 'about', 'into', 'over', 'after', 'before', 'must', 'than', 'then',
  'their', 'there', 'also', 'only', 'more', 'some', 'such', 'any', 'each',
])

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function extractQueryTerms(query: string): string[] {
  const seen = new Set<string>()
  const terms: string[] = []
  const rawTokens = query.toLowerCase().split(/[^a-z0-9]+/i)
  for (const token of rawTokens) {
    if (token.length < 3 || STOPWORDS.has(token) || seen.has(token)) {
      continue
    }
    seen.add(token)
    terms.push(token)
  }
  return terms.sort((a, b) => b.length - a.length)
}

export function highlightText(text: string, query: string): ReactNode {
  const terms = extractQueryTerms(query)
  if (terms.length === 0) {
    return text
  }

  const pattern = new RegExp(`(${terms.map(escapeRegex).join('|')})`, 'gi')
  const parts = text.split(pattern)
  const termSet = new Set(terms)

  return parts.map((part, index) => {
    if (termSet.has(part.toLowerCase())) {
      return (
        <mark
          key={`${index}-${part}`}
          className="rounded bg-indigo-500/25 px-0.5 text-indigo-100 ring-1 ring-inset ring-indigo-400/30"
        >
          {part}
        </mark>
      )
    }
    return <span key={`${index}-${part.slice(0, 8)}`}>{part}</span>
  })
}
