import { useRef, useState, type DragEvent } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  Trash2,
  UploadCloud,
  XCircle,
} from 'lucide-react'
import { api, ApiError, type DocumentItem } from '../lib/api'

const ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.txt']
const MAX_BYTES = 10 * 1024 * 1024

interface UploadStatus {
  name: string
  state: 'uploading' | 'done' | 'error'
  message?: string
}

interface LibraryViewProps {
  documents: DocumentItem[]
  loading: boolean
  error: string | null
  onRefresh: () => Promise<void>
}

function formatRelativeTime(iso: string): string {
  const date = new Date(iso)
  const diffSeconds = Math.floor((Date.now() - date.getTime()) / 1000)
  if (Number.isNaN(diffSeconds)) return iso
  if (diffSeconds < 60) return 'just now'
  if (diffSeconds < 3600) return `${Math.floor(diffSeconds / 60)}m ago`
  if (diffSeconds < 86_400) return `${Math.floor(diffSeconds / 3600)}h ago`
  return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })
}

export function LibraryView({ documents, loading, error, onRefresh }: LibraryViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [uploads, setUploads] = useState<UploadStatus[]>([])
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  const validateFile = (file: File): string | null => {
    const lower = file.name.toLowerCase()
    if (!ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
      return 'Only PDF, DOCX, and TXT files are supported.'
    }
    if (file.size === 0) {
      return 'File is empty.'
    }
    if (file.size > MAX_BYTES) {
      return 'File exceeds the 10 MB limit.'
    }
    return null
  }

  const processFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList)
    if (files.length === 0) return

    setActionError(null)
    const initial: UploadStatus[] = files.map((file) => ({
      name: file.name,
      state: 'uploading',
    }))
    setUploads(initial)

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i]
      const validationError = validateFile(file)
      if (validationError) {
        setUploads((prev) =>
          prev.map((item, idx) =>
            idx === i ? { ...item, state: 'error', message: validationError } : item,
          ),
        )
        continue
      }

      try {
        const created = await api.uploadDocument(file)
        const embeddedSummary =
          created.chunk_count > 0
            ? `${created.embedded_chunk_count}/${created.chunk_count} chunks embedded`
            : 'Indexed'
        setUploads((prev) =>
          prev.map((item, idx) =>
            idx === i ? { ...item, state: 'done', message: embeddedSummary } : item,
          ),
        )
      } catch (err) {
        const message = err instanceof ApiError ? err.message : 'Upload failed.'
        setUploads((prev) =>
          prev.map((item, idx) => (idx === i ? { ...item, state: 'error', message } : item)),
        )
      }
    }

    await onRefresh()
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    void processFiles(event.dataTransfer.files)
  }

  const handleDelete = async (docId: string) => {
    setDeletingId(docId)
    setActionError(null)
    try {
      await api.deleteDocument(docId)
      setConfirmDeleteId(null)
      await onRefresh()
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : 'Unable to delete document.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Document Library</h1>
        <p className="mt-1 text-sm text-slate-400">
          Upload PDF, DOCX, or TXT files. Documents are chunked, indexed for PostgreSQL full-text
          search, and embedded locally with FastEmbed (<span className="font-mono text-xs text-slate-300">bge-small-en-v1.5</span>).
        </p>
      </header>

      {/* Drag & drop upload zone */}
      <div
        role="button"
        tabIndex={0}
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            fileInputRef.current?.click()
          }
        }}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition ${
          dragging
            ? 'border-indigo-400 bg-indigo-500/10'
            : 'border-slate-700/80 bg-slate-900/40 hover:border-slate-600 hover:bg-slate-900/70'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,application/pdf,text/plain,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
          className="hidden"
          onChange={(e) => {
            if (e.target.files) {
              void processFiles(e.target.files)
              e.target.value = ''
            }
          }}
        />
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-indigo-400">
          <UploadCloud className="h-6 w-6" />
        </div>
        <p className="text-sm font-medium text-slate-100">
          Drop files here or <span className="text-indigo-400">browse your computer</span>
        </p>
        <p className="mt-1 text-xs text-slate-500">PDF, DOCX, or TXT · Up to 10 MB per file</p>
      </div>

      {/* Sequential upload status list */}
      {uploads.length > 0 && (
        <div className="space-y-2 rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Recent uploads
            </p>
            <button
              type="button"
              onClick={() => setUploads([])}
              className="text-xs text-slate-500 hover:text-slate-300"
            >
              Clear
            </button>
          </div>
          <ul className="space-y-1.5">
            {uploads.map((item, index) => (
              <li
                key={`${item.name}-${index}`}
                className="flex items-center justify-between gap-3 rounded-lg bg-slate-950/60 px-3 py-2 text-xs"
              >
                <span className="flex min-w-0 items-center gap-2">
                  {item.state === 'uploading' && (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-400" />
                  )}
                  {item.state === 'done' && (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  )}
                  {item.state === 'error' && (
                    <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                  )}
                  <span className="truncate font-medium text-slate-200">{item.name}</span>
                </span>
                <span
                  className={`shrink-0 ${
                    item.state === 'error' ? 'text-rose-300' : 'text-slate-400'
                  }`}
                >
                  {item.state === 'uploading' ? 'Uploading & embedding…' : item.message}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {(error || actionError) && (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
        >
          {actionError ?? error}
        </div>
      )}

      {/* Documents table/list */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-3.5">
          <h2 className="text-sm font-medium text-slate-200">
            Indexed Documents <span className="ml-1 text-slate-500">({documents.length})</span>
          </h2>
        </div>

        {loading && documents.length === 0 ? (
          <div className="flex items-center justify-center gap-2 px-6 py-12 text-sm text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading documents…
          </div>
        ) : documents.length === 0 ? (
          <div className="px-6 py-14 text-center">
            <FileText className="mx-auto mb-3 h-8 w-8 text-slate-600" />
            <p className="text-sm font-medium text-slate-300">Your library is empty</p>
            <p className="mt-1 text-xs text-slate-500">
              Upload a runbook, policy, or report above to enable hybrid search and grounded Q&A.
            </p>
          </div>
        ) : (
          <ul className="divide-y divide-slate-800/70">
            {documents.map((doc) => {
              const allEmbedded =
                doc.chunk_count > 0 && doc.embedded_chunk_count === doc.chunk_count
              const partial = doc.chunk_count > 0 && doc.embedded_chunk_count < doc.chunk_count
              const isConfirming = confirmDeleteId === doc.id
              const isDeleting = deletingId === doc.id

              return (
                <li
                  key={doc.id}
                  className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center sm:justify-between hover:bg-slate-900/60 transition"
                >
                  <div className="flex min-w-0 items-start gap-3">
                    <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-800 bg-slate-950 text-indigo-400">
                      <FileText className="h-4 w-4" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-slate-100">{doc.filename}</p>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300 ring-1 ring-inset ring-emerald-500/20 capitalize">
                          {doc.status}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${
                            allEmbedded
                              ? 'bg-indigo-500/10 text-indigo-300 ring-indigo-500/20'
                              : partial
                                ? 'bg-amber-500/10 text-amber-300 ring-amber-500/25'
                                : 'bg-slate-800 text-slate-400 ring-slate-700'
                          }`}
                        >
                          {partial && <AlertTriangle className="h-3 w-3" />}
                          embedded {doc.embedded_chunk_count}/{doc.chunk_count}
                        </span>
                        <span className="text-slate-500">{formatRelativeTime(doc.created_at)}</span>
                      </div>
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-2 self-end sm:self-center">
                    {isConfirming ? (
                      <>
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleDelete(doc.id)}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-rose-500 disabled:opacity-60"
                        >
                          {isDeleting && <Loader2 className="h-3 w-3 animate-spin" />}
                          Confirm delete
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => setConfirmDeleteId(null)}
                          className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(doc.id)}
                        aria-label={`Delete ${doc.filename}`}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 px-2.5 py-1.5 text-xs text-slate-400 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete
                      </button>
                    )}
                  </div>
                </li>
              )
            })}
          </ul>
        )}
      </section>
    </div>
  )
}
