import { useEffect, useState, type ReactNode } from 'react'
import { FolderOpen, LogOut, MessageSquareQuote, Search } from 'lucide-react'
import { api, type HealthResponse } from '../lib/api'
import { useAuth } from '../context/AuthContext'

export type NavTab = 'ask' | 'search' | 'library'

interface AppShellProps {
  activeTab: NavTab
  onTabChange: (tab: NavTab) => void
  documentCount: number
  children: ReactNode
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; description: string; icon: typeof Search }> = [
  { id: 'ask', label: 'Ask', description: 'Grounded RAG Q&A', icon: MessageSquareQuote },
  { id: 'search', label: 'Search', description: 'Hybrid & semantic', icon: Search },
  { id: 'library', label: 'Library', description: 'Upload & manage', icon: FolderOpen },
]

export function AppShell({ activeTab, onTabChange, documentCount, children }: AppShellProps) {
  const { user, logout } = useAuth()
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState(false)

  useEffect(() => {
    let active = true

    const poll = () => {
      api
        .health()
        .then((res) => {
          if (!active) return
          setHealth(res)
          setHealthError(false)
        })
        .catch(() => {
          if (!active) return
          setHealth(null)
          setHealthError(true)
        })
    }

    poll()
    const timer = window.setInterval(poll, 30_000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const isHealthy = health?.status === 'ok' && health.database === 'ok'
  const statusLabel = healthError
    ? 'API unreachable'
    : !health
      ? 'Checking API…'
      : isHealthy
        ? 'API & DB online'
        : 'Database degraded'

  const statusDotClass = healthError
    ? 'bg-rose-500'
    : !health
      ? 'bg-slate-500 animate-pulse'
      : isHealthy
        ? 'bg-emerald-400'
        : 'bg-amber-400'

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 md:flex">
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col justify-between border-r border-slate-800/80 bg-slate-950/90 p-5 md:flex">
        <div>
          <div className="mb-8 flex items-center gap-3 px-1">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-slate-700 bg-slate-900">
              <span className="text-base font-bold text-indigo-400">N</span>
            </div>
            <div>
              <p className="text-sm font-semibold tracking-wide text-white">NEXUS</p>
              <p className="text-[11px] text-slate-400">Document Intelligence</p>
            </div>
          </div>

          <nav aria-label="Workspace navigation" className="space-y-1.5">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const active = activeTab === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onTabChange(item.id)}
                  className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-left transition ${
                    active
                      ? 'bg-indigo-500/15 text-indigo-200 ring-1 ring-inset ring-indigo-400/25'
                      : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                  }`}
                >
                  <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-indigo-400' : 'text-slate-500'}`} />
                  <span className="min-w-0 flex-1">
                    <span className="block text-sm font-medium">{item.label}</span>
                    <span className="block truncate text-[11px] text-slate-500">
                      {item.description}
                    </span>
                  </span>
                  {item.id === 'library' && (
                    <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
                      {documentCount}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>
        </div>

        <div className="space-y-3 border-t border-slate-800/80 pt-4">
          <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 px-3 py-2.5">
            <div className="flex items-center gap-2">
              <span className={`h-2 w-2 rounded-full ${statusDotClass}`} />
              <span className="text-xs font-medium text-slate-300">{statusLabel}</span>
            </div>
            {health?.models && (
              <p className="mt-1 truncate text-[11px] text-slate-500" title={health.models.generation}>
                LLM: {health.models.generation}
              </p>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 px-1">
            <div className="min-w-0">
              <p className="truncate text-xs font-medium text-slate-200" title={user?.email}>
                {user?.email}
              </p>
              <p className="text-[11px] text-slate-500 capitalize">{user?.role ?? 'member'}</p>
            </div>
            <button
              type="button"
              onClick={logout}
              title="Sign out"
              aria-label="Sign out"
              className="rounded-lg p-2 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* Mobile top bar */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/95 px-4 py-3 backdrop-blur-sm md:hidden">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-900">
              <span className="text-sm font-bold text-indigo-400">N</span>
            </div>
            <span className="text-sm font-semibold text-white">NEXUS</span>
            <span className={`h-2 w-2 rounded-full ${statusDotClass}`} title={statusLabel} />
          </div>
          <button
            type="button"
            onClick={logout}
            aria-label="Sign out"
            className="flex items-center gap-1.5 rounded-lg border border-slate-800 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-900"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign out
          </button>
        </div>
        <nav aria-label="Mobile navigation" className="mt-3 grid grid-cols-3 gap-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = activeTab === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-medium transition ${
                  active
                    ? 'bg-indigo-500/15 text-indigo-200 ring-1 ring-inset ring-indigo-400/25'
                    : 'bg-slate-900/60 text-slate-400'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
                {item.id === 'library' ? ` (${documentCount})` : ''}
              </button>
            )
          })}
        </nav>
      </header>

      {/* Main workspace */}
      <main className="min-w-0 flex-1 overflow-x-hidden">
        <div className="mx-auto max-w-5xl px-4 py-6 sm:px-8 sm:py-8">{children}</div>
      </main>
    </div>
  )
}
