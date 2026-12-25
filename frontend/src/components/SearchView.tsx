import { useState, type FormEvent } from 'react'
import { FileText, Loader2, Search, Sparkles } from 'lucide-react'
import {
  api,
  ApiError,
  type HybridSearchResult,
  type SemanticSearchResult,
} from '../lib/api'
import { highlightText } from '../lib/highlight'
import type { DrawerSource } from './SourceDrawer'

type SearchMode = 'hybrid' | 'semantic'

interface SearchViewProps {
  documentCount: number
  onGoToLibrary: () => void
  onSelectSource: (source: DrawerSource) => void
}

type UnifiedResult =
  | { mode: 'hybrid'; item: HybridSearchResult }
  | { mode: 'semantic'; item: SemanticSearchResult }

export function SearchView({ documentCount, onGoToLibrary, onSelectSource }: SearchViewProps) {
  const [mode, setMode] = useState<SearchMode>('hybrid')
  const [query, setQuery] = useState('')
  const [topK, setTopK] = useState(5)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [submittedQuery, setSubmittedQuery] = useState('')
  const [results, setResults] = useState<UnifiedResult[] | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    const cleaned = query.trim()
    if (!cleaned) return

    setLoading(true)
    setError(null)
    setSubmittedQuery(cleaned)
    try {
      if (mode === 'hybrid') {
        const res = await api.searchHybrid(cleaned, topK)
        setResults(res.results.map((item) => ({ mode: 'hybrid', item })))
      } else {
        const res = await api.searchSemantic(cleaned, topK)
        setResults(res.results.map((item) => ({ mode: 'semantic', item })))
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Search failed.')
      setResults(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Retrieval Search</h1>
        <p className="mt-1 text-sm text-slate-400">
          Inspect raw passages retrieved via Hybrid RRF (pgvector + PostgreSQL full-text search) or
          dense semantic similarity alone.
        </p>
      </header>

      <form
        onSubmit={handleSubmit}
        className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/50 p-4"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search your documents (e.g. restore checksum verification)…"
              aria-label="Search query"
              className="w-full rounded-xl border border-slate-700 bg-slate-950/80 py-2.5 pr-4 pl-10 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-indigo-500 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
            Search
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div
            role="radiogroup"
            aria-label="Retrieval mode"
            className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-1"
          >
            {(['hybrid', 'semantic'] as const).map((option) => (
              <button
                key={option}
                type="button"
                role="radio"
                aria-checked={mode === option}
                onClick={() => setMode(option)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition capitalize ${
                  mode === option
                    ? 'bg-indigo-500/20 text-indigo-200 ring-1 ring-inset ring-indigo-400/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {option === 'hybrid' ? 'Hybrid (RRF)' : 'Semantic Only'}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-400">
            Top K
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-indigo-500"
            >
              {[3, 5, 10, 20].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
        >
          {error}
        </div>
      )}

      {results === null && !loading && (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/20 px-6 py-14 text-center">
          <Sparkles className="mx-auto mb-3 h-7 w-7 text-slate-600" />
          {documentCount === 0 ? (
            <>
              <p className="text-sm font-medium text-slate-300">No documents uploaded yet</p>
              <p className="mt-1 text-xs text-slate-500">
                Add at least one document in the Library before running searches.
              </p>
              <button
                type="button"
                onClick={onGoToLibrary}
                className="mt-4 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                Go to Library
              </button>
            </>
          ) : (
            <>
              <p className="text-sm font-medium text-slate-300">Run a query to inspect relevance scores</p>
              <p className="mt-1 text-xs text-slate-500">
                Click any result card to open the full chunk text and retrieval metrics.
              </p>
            </>
          )}
        </div>
      )}

      {loading && (
        <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin" />
          Running {mode} retrieval…
        </div>
      )}

      {results !== null && !loading && results.length === 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-300">
            No matching passages for &ldquo;{submittedQuery}&rdquo;
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Try different keywords or verify your documents have completed embedding in the Library.
          </p>
        </div>
      )}

      {results !== null && !loading && results.length > 0 && (
        <div className="space-y-3">
          <p className="text-xs text-slate-400">
            Showing {results.length} passage{results.length === 1 ? '' : 's'} for{' '}
            <span className="font-medium text-slate-200">&ldquo;{submittedQuery}&rdquo;</span>
          </p>

          {results.map((entry, idx) => {
            const isHybrid = entry.mode === 'hybrid'
            const semanticDistance = isHybrid
              ? entry.item.semantic_distance
              : entry.item.cosine_distance
            const similarity =
              semanticDistance !== null ? Math.max(0, Math.min(1, 1 - semanticDistance)) : null
            const rrfScore = isHybrid ? entry.item.rrf_score : null
            const keywordRank = isHybrid ? entry.item.keyword_rank : null
            const matchedBy = isHybrid ? entry.item.matched_by : ['semantic']

            return (
              <button
                key={`${entry.item.chunk_id}-${idx}`}
                type="button"
                onClick={() =>
                  onSelectSource({
                    label: `#${idx + 1}`,
                    filename: entry.item.filename,
                    chunkId: entry.item.chunk_id,
                    chunkText: entry.item.chunk_text,
                    rrfScore,
                    semanticDistance,
                    keywordRank,
                    query: submittedQuery,
                  })
                }
                className="block w-full rounded-2xl border border-slate-800 bg-slate-900/50 p-5 text-left transition hover:border-indigo-500/40 hover:bg-slate-900/80"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                      #{idx + 1}
                    </span>
                    <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                    <span className="truncate text-sm font-medium text-slate-100">
                      {entry.item.filename}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {matchedBy.map((tag) => (
                      <span
                        key={tag}
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ring-1 ring-inset ${
                          tag === 'semantic'
                            ? 'bg-emerald-500/10 text-emerald-300 ring-emerald-500/25'
                            : 'bg-sky-500/10 text-sky-300 ring-sky-500/25'
                        }`}
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>

                <p className="mt-3 line-clamp-3 text-sm leading-relaxed text-slate-300">
                  {highlightText(entry.item.chunk_text, submittedQuery)}
                </p>

                <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-slate-800/70 pt-3 text-xs">
                  {rrfScore !== null && (
                    <span className="font-mono text-slate-300">
                      <span className="text-slate-500">RRF:</span> {rrfScore.toFixed(4)}
                    </span>
                  )}
                  {similarity !== null && (
                    <span className="inline-flex items-center gap-2 font-mono text-emerald-300">
                      <span className="text-slate-500">Sim:</span>
                      <span className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-800">
                        <span
                          className="block h-full rounded-full bg-emerald-400"
                          style={{ width: `${Math.round(similarity * 100)}%` }}
                        />
                      </span>
                      {(similarity * 100).toFixed(1)}%
                    </span>
                  )}
                  {keywordRank !== null && (
                    <span className="font-mono text-sky-300">
                      <span className="text-slate-500">FTS:</span> {keywordRank.toFixed(3)}
                    </span>
                  )}
                </div>
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
