import { useEffect } from 'react'
import { FileText, Hash, X } from 'lucide-react'
import { highlightText } from '../lib/highlight'

export interface DrawerSource {
  label?: string
  filename: string
  chunkId: string
  chunkText: string
  rrfScore?: number | null
  semanticDistance?: number | null
  keywordRank?: number | null
  query?: string
}

interface SourceDrawerProps {
  source: DrawerSource | null
  onClose: () => void
}

export function SourceDrawer({ source, onClose }: SourceDrawerProps) {
  useEffect(() => {
    if (!source) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [source, onClose])

  if (!source) return null

  const similarity =
    source.semanticDistance !== null && source.semanticDistance !== undefined
      ? Math.max(0, Math.min(1, 1 - source.semanticDistance))
      : null

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Source excerpt preview"
    >
      <div
        className="absolute inset-0 bg-black/60 backdrop-blur-[2px]"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className="relative z-10 flex h-full w-full max-w-lg flex-col border-l border-slate-800 bg-slate-950 shadow-2xl">
        <header className="flex items-start justify-between gap-4 border-b border-slate-800 px-6 py-5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              {source.label && (
                <span className="rounded-md bg-indigo-500/20 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-300 ring-1 ring-inset ring-indigo-400/30">
                  {source.label}
                </span>
              )}
              <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-white truncate">
                <FileText className="h-4 w-4 shrink-0 text-slate-400" />
                <span className="truncate">{source.filename}</span>
              </span>
            </div>
            <p className="mt-1.5 flex items-center gap-1 font-mono text-[11px] text-slate-500 break-all">
              <Hash className="h-3 w-3 shrink-0" />
              {source.chunkId}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close source preview"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
          {(source.rrfScore != null || source.semanticDistance != null || source.keywordRank != null) && (
            <div className="grid grid-cols-3 gap-2.5">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-500">RRF Score</p>
                <p className="mt-1 font-mono text-sm font-semibold text-slate-100">
                  {source.rrfScore != null ? source.rrfScore.toFixed(4) : '—'}
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-500">Cosine Sim.</p>
                <p className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                  {similarity !== null ? `${(similarity * 100).toFixed(1)}%` : '—'}
                </p>
                {source.semanticDistance != null && (
                  <p className="font-mono text-[10px] text-slate-500">
                    d={source.semanticDistance.toFixed(3)}
                  </p>
                )}
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-500">FTS Rank</p>
                <p className="mt-1 font-mono text-sm font-semibold text-indigo-300">
                  {source.keywordRank != null ? source.keywordRank.toFixed(3) : '—'}
                </p>
              </div>
            </div>
          )}

          <div>
            <p className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
              Retrieved Chunk Text
            </p>
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-200">
              {source.query ? highlightText(source.chunkText, source.query) : source.chunkText}
            </div>
          </div>
        </div>
      </aside>
    </div>
  )
}
