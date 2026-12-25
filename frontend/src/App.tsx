import { useCallback, useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { AppShell, type NavTab } from './components/AppShell'
import { AskView } from './components/AskView'
import { AuthScreen } from './components/AuthScreen'
import { LibraryView } from './components/LibraryView'
import { SearchView } from './components/SearchView'
import { SourceDrawer, type DrawerSource } from './components/SourceDrawer'
import { AuthProvider, useAuth } from './context/AuthContext'
import { api, ApiError, type DocumentItem } from './lib/api'

function Workspace() {
  const { user, initializing } = useAuth()
  const [activeTab, setActiveTab] = useState<NavTab>('ask')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [docsLoading, setDocsLoading] = useState(false)
  const [docsError, setDocsError] = useState<string | null>(null)
  const [drawerSource, setDrawerSource] = useState<DrawerSource | null>(null)

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true)
    setDocsError(null)
    try {
      const list = await api.listDocuments()
      setDocuments(list)
    } catch (err) {
      setDocsError(err instanceof ApiError ? err.message : 'Unable to load documents.')
    } finally {
      setDocsLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!user) {
      setDocuments([])
      setDrawerSource(null)
      return
    }
    void refreshDocuments()
  }, [user, refreshDocuments])

  if (initializing) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-slate-950 text-slate-300">
        <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
        <p className="text-sm">Validating session…</p>
      </div>
    )
  }

  if (!user) {
    return <AuthScreen />
  }

  return (
    <AppShell
      activeTab={activeTab}
      onTabChange={setActiveTab}
      documentCount={documents.length}
    >
      {activeTab === 'ask' && (
        <AskView
          documentCount={documents.length}
          onGoToLibrary={() => setActiveTab('library')}
          onSelectSource={setDrawerSource}
        />
      )}
      {activeTab === 'search' && (
        <SearchView
          documentCount={documents.length}
          onGoToLibrary={() => setActiveTab('library')}
          onSelectSource={setDrawerSource}
        />
      )}
      {activeTab === 'library' && (
        <LibraryView
          documents={documents}
          loading={docsLoading}
          error={docsError}
          onRefresh={refreshDocuments}
        />
      )}
      <SourceDrawer source={drawerSource} onClose={() => setDrawerSource(null)} />
    </AppShell>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <Workspace />
    </AuthProvider>
  )
}
