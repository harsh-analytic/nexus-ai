import { useEffect, useState, type FormEvent, type KeyboardEvent, type ReactNode } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  FileText,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
} from 'lucide-react'
import { api, ApiError, type AnswerResponse, type RetrievedSource } from '../lib/api'
import type { DrawerSource } from './SourceDrawer'

interface QaTurn {
  id: string
  question: string
  response?: AnswerResponse
  error?: string
  errorStatus?: number
}

interface AskViewProps {
  documentCount: number
  onGoToLibrary: () => void
  onSelectSource: (source: DrawerSource) => void
}

const SUGGESTED_QUESTIONS = [
  'What is required before resetting elevated access?',
  'Who must be paged immediately for a Sev1 incident?',
  'What check must be completed after a backup restore test?',
  'Who won the 2018 FIFA World Cup?',
]

const ABSTENTION_REASON_COPY: Record<string, { title: string; detail: string }> = {
  no_evidence: {
    title: 'No matching documents',
    detail: 'Hybrid retrieval returned zero chunks from your document library for this query.',
  },
  low_relevance: {
    title: 'Pre-generation relevance gate',
    detail:
      'No lexical keyword matches were found and the closest semantic chunk exceeded the cosine distance threshold, so NEXUS skipped generation.',
  },
  model_insufficient: {
    title: 'Evidence did not support an answer',
    detail: 'The retrieved excerpts were inspected by the model, which reported insufficient evidence.',
  },
  invalid_citation: {
    title: 'Unverified citation rejected',
    detail: 'A citation emitted by the model did not match any retrieved chunk ID and was blocked.',
  },
  invalid_model_output: {
    title: 'Malformed generation response',
    detail: 'The model output failed strict JSON schema validation and was rejected safely.',
  },
  no_citations: {
    title: 'Missing supporting citations',
    detail: 'An answer without verifiable source citations is never displayed.',
  },
}

function renderAnswerWithChips(
  answer: string,
  sources: RetrievedSource[],
  question: string,
  onSelectSource: (source: DrawerSource) => void,
): ReactNode {
  const byLabel = new Map<string, RetrievedSource>()
  for (const src of sources) {
    byLabel.set(src.label, src)
  }

  const parts = answer.split(/(\[S\d+\])/g)
  return parts.map((part, index) => {
    const match = /^\[(S\d+)\]$/.exec(part)
    if (match) {
      const label = match[1]
      const src = byLabel.get(label)
      if (src) {
        return (
          <button
            key={`${index}-${label}`}
            type="button"
            onClick={() =>
              onSelectSource({
                label: src.label,
                filename: src.filename,
                chunkId: src.chunk_id,
                chunkText: src.chunk_text,
                rrfScore: src.rrf_score,
                semanticDistance: src.semantic_distance,
                keywordRank: src.keyword_rank,
                query: question,
              })
            }
            title={`Inspect ${src.filename}`}
            className="mx-0.5 inline-flex items-center rounded-md bg-indigo-500/20 px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold text-indigo-200 ring-1 ring-inset ring-indigo-400/35 transition hover:bg-indigo-500/35"
          >
            {label}
          </button>
        )
      }
    }
    return <span key={`${index}-${part.slice(0, 8)}`}>{part}</span>
  })
}

export function AskView({ documentCount, onGoToLibrary, onSelectSource }: AskViewProps) {
  const [question, setQuestion] = useState('')
  const [topK, setTopK] = useState(5)
  const [submitting, setSubmitting] = useState(false)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [history, setHistory] = useState<QaTurn[]>([])

  useEffect(() => {
    if (!submitting) {
      setElapsedSeconds(0)
      return
    }
    const started = Date.now()
    const interval = window.setInterval(() => {
      setElapsedSeconds((Date.now() - started) / 1000)
    }, 100)
    return () => window.clearInterval(interval)
  }, [submitting])

  const submitQuestion = async (rawQuestion: string) => {
    const cleaned = rawQuestion.trim()
    if (!cleaned || submitting) return

    const turnId = `${Date.now()}-${Math.random().toString(16).slice(2)}`
    setQuestion('')
    setSubmitting(true)
    setHistory((prev) => [{ id: turnId, question: cleaned }, ...prev])

    try {
      const response = await api.ask(cleaned, topK)
      setHistory((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, response } : turn)),
      )
    } catch (err) {
      const message =
        err instanceof ApiError && err.status === 503
          ? 'The local Ollama generation service is unavailable. Verify Ollama is running with the configured model and retry.'
          : err instanceof ApiError
            ? err.message
            : 'Failed to generate an answer.'
      setHistory((prev) =>
        prev.map((turn) =>
          turn.id === turnId
            ? {
                ...turn,
                error: message,
                errorStatus: err instanceof ApiError ? err.status : undefined,
              }
            : turn,
        ),
      )
    } finally {
      setSubmitting(false)
    }
  }

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    void submitQuestion(question)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void submitQuestion(question)
    }
  }

  const openSource = (src: RetrievedSource, queryText: string) => {
    onSelectSource({
      label: src.label,
      filename: src.filename,
      chunkId: src.chunk_id,
      chunkText: src.chunk_text,
      rrfScore: src.rrf_score,
      semanticDistance: src.semantic_distance,
      keywordRank: src.keyword_rank,
      query: queryText,
    })
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Grounded Q&amp;A</h1>
        <p className="mt-1 text-sm text-slate-400">
          Every answer is validated against retrieved chunk IDs before display. Weak or off-topic
          queries trigger an explicit abstention instead of hallucinating.
        </p>
      </header>

      {/* Question composer */}
      <form
        onSubmit={handleSubmit}
        className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/50 p-4"
      >
        <textarea
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={submitting}
          placeholder="Ask a question grounded in your uploaded documents… (Enter to submit, Shift+Enter for newline)"
          aria-label="Ask a question"
          className="w-full resize-none rounded-xl border border-slate-700 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-400">
            Evidence chunks (top_k)
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={submitting}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-indigo-500"
            >
              {[3, 5, 8, 10].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>

          <button
            type="submit"
            disabled={submitting || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-500 px-4 py-2 text-sm font-medium text-white shadow-lg shadow-indigo-500/15 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Waiting ({elapsedSeconds.toFixed(1)}s)
              </>
            ) : (
              <>
                <Send className="h-4 w-4" />
                Ask NEXUS
              </>
            )}
          </button>
        </div>
      </form>

      {/* Empty state / suggestions */}
      {history.length === 0 && (
        documentCount === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/25 px-6 py-14 text-center">
            <Sparkles className="mx-auto mb-3 h-7 w-7 text-slate-600" />
            <p className="text-sm font-medium text-slate-200">Upload a document to get started</p>
            <p className="mt-1 text-xs text-slate-500">
              NEXUS only answers from your owner-scoped library. Upload a PDF, DOCX, or TXT file first.
            </p>
            <button
              type="button"
              onClick={onGoToLibrary}
              className="mt-4 rounded-xl bg-indigo-500/15 px-4 py-2 text-xs font-medium text-indigo-300 ring-1 ring-inset ring-indigo-400/30 transition hover:bg-indigo-500/25"
            >
              Open Library
            </button>
          </div>
        ) : (
          <div className="space-y-2.5">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
              Try an example prompt
            </p>
            <div className="grid gap-2 sm:grid-cols-2">
              {SUGGESTED_QUESTIONS.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => void submitQuestion(suggestion)}
                  className="rounded-xl border border-slate-800 bg-slate-900/40 px-4 py-3 text-left text-xs text-slate-300 transition hover:border-indigo-500/40 hover:bg-slate-900/80 hover:text-white"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )
      )}

      {/* Session Q&A history */}
      <div className="space-y-5">
        {history.map((turn) => {
          const res = turn.response
          const sourceById = new Map<string, RetrievedSource>()
          if (res) {
            for (const src of res.sources) sourceById.set(src.chunk_id, src)
          }

          return (
            <article
              key={turn.id}
              className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/40"
            >
              <div className="border-b border-slate-800/80 bg-slate-900/70 px-5 py-3.5">
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Question
                </p>
                <p className="mt-1 text-sm font-medium text-white">{turn.question}</p>
              </div>

              <div className="p-5">
                {!res && !turn.error && (
                  <div className="flex items-center gap-3 text-sm text-slate-400">
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
                    <span>
                      Retrieving evidence &amp; verifying grounded answer…{' '}
                      <span className="font-mono text-xs text-slate-500">
                        {elapsedSeconds.toFixed(1)}s
                      </span>
                    </span>
                  </div>
                )}

                {turn.error && (
                  <div
                    role="alert"
                    className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    <div>
                      <p className="font-medium">
                        {turn.errorStatus === 503 ? 'Generation service unavailable' : 'Request error'}
                      </p>
                      <p className="mt-0.5 text-xs text-rose-200/80">{turn.error}</p>
                    </div>
                  </div>
                )}

                {res && res.abstained && (
                  <div className="space-y-4">
                    <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-4">
                      <div className="flex items-start gap-3">
                        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
                        <div className="min-w-0 flex-1">
                          <p className="text-sm font-semibold text-amber-200">
                            Insufficient evidence — NEXUS declined to answer
                          </p>
                          <p className="mt-1 text-sm text-amber-100/85">{res.answer}</p>
                          {res.abstention_reason && ABSTENTION_REASON_COPY[res.abstention_reason] && (
                            <p className="mt-2 rounded-lg bg-amber-950/60 px-3 py-2 text-xs text-amber-200/90 ring-1 ring-inset ring-amber-500/20">
                              <span className="font-semibold">
                                {ABSTENTION_REASON_COPY[res.abstention_reason].title}:
                              </span>{' '}
                              {ABSTENTION_REASON_COPY[res.abstention_reason].detail}
                            </p>
                          )}
                        </div>
                      </div>
                    </div>

                    {res.timings && (
                      <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-slate-500">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" />
                          retrieval {res.timings.retrieval_ms ?? 0} ms
                        </span>
                        <span>generation {res.timings.generation_ms ?? 0} ms</span>
                      </div>
                    )}

                    {res.sources.length > 0 && (
                      <div className="space-y-2">
                        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                          Closest evidence retrieved
                        </p>
                        <div className="grid gap-2">
                          {res.sources.map((src) => (
                            <button
                              key={src.chunk_id}
                              type="button"
                              onClick={() => openSource(src, turn.question)}
                              className="flex items-start justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 px-3.5 py-2.5 text-left transition hover:border-amber-500/35"
                            >
                              <div className="min-w-0">
                                <div className="flex items-center gap-2 text-xs">
                                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-300">
                                    {src.label}
                                  </span>
                                  <span className="truncate font-medium text-slate-200">
                                    {src.filename}
                                  </span>
                                </div>
                                <p className="mt-1 line-clamp-2 text-xs text-slate-400">
                                  {src.chunk_text}
                                </p>
                              </div>
                              <span className="shrink-0 font-mono text-[11px] text-slate-500">
                                {src.semantic_distance !== null
                                  ? `d=${src.semantic_distance.toFixed(3)}`
                                  : `rrf=${src.rrf_score.toFixed(3)}`}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {res && !res.abstained && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300 ring-1 ring-inset ring-emerald-500/25">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Grounded · {res.citations.length} citation
                        {res.citations.length === 1 ? '' : 's'}
                      </span>

                      <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-500">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" />
                          retrieval {res.timings.retrieval_ms ?? 0} ms
                        </span>
                        <span>generation {res.timings.generation_ms ?? 0} ms</span>
                      </div>
                    </div>

                    <p className="text-sm leading-relaxed text-slate-100 whitespace-pre-wrap">
                      {renderAnswerWithChips(res.answer, res.sources, turn.question, onSelectSource)}
                    </p>

                    <div className="space-y-2 border-t border-slate-800/80 pt-4">
                      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                        Cited sources
                      </p>
                      <div className="grid gap-2">
                        {res.citations.map((citation) => {
                          const fullSource = sourceById.get(citation.chunk_id)
                          return (
                            <button
                              key={citation.chunk_id}
                              type="button"
                              onClick={() =>
                                onSelectSource({
                                  label: citation.label || undefined,
                                  filename: citation.filename,
                                  chunkId: citation.chunk_id,
                                  chunkText: fullSource?.chunk_text ?? citation.excerpt,
                                  rrfScore: citation.rrf_score,
                                  semanticDistance: fullSource?.semantic_distance ?? null,
                                  keywordRank: fullSource?.keyword_rank ?? null,
                                  query: turn.question,
                                })
                              }
                              className="flex items-start gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-left transition hover:border-indigo-500/40"
                            >
                              {citation.label && (
                                <span className="mt-0.5 rounded-md bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-300 ring-1 ring-inset ring-indigo-400/30">
                                  {citation.label}
                                </span>
                              )}
                              <div className="min-w-0 flex-1">
                                <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                                  <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                                  <span className="truncate">{citation.filename}</span>
                                </div>
                                {citation.excerpt && (
                                  <p className="mt-1 line-clamp-2 text-xs text-slate-400">
                                    {citation.excerpt}
                                  </p>
                                )}
                              </div>
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </article>
          )
        })}
      </div>
    </div>
  )
}
