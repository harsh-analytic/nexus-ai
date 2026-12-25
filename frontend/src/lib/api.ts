const RAW_BASE =
  import.meta.env.VITE_API_URL || import.meta.env.VITE_API_BASE_URL || '/api'
const API_BASE = RAW_BASE.replace(/\/+$/, '')

export const TOKEN_STORAGE_KEY = 'nexus.token'
export const UNAUTHORIZED_EVENT = 'nexus:unauthorized'

export interface UserProfile {
  id: string
  email: string
  role: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  service: string
  version: string
  database: 'ok' | 'unavailable'
  models: {
    embedding: string
    generation: string
  }
}

export interface DocumentItem {
  id: string
  filename: string
  content_type: string
  status: string
  created_at: string
  chunk_count: number
  embedded_chunk_count: number
}

export interface DocumentUploadResponse {
  id: string
  filename: string
  status: string
  created_at: string
  chunk_count: number
  embedded_chunk_count: number
}

export interface SemanticSearchResult {
  document_id: string
  filename: string
  chunk_id: string
  chunk_text: string
  cosine_distance: number
}

export interface HybridSearchResult {
  document_id: string
  filename: string
  chunk_id: string
  chunk_text: string
  rrf_score: number
  semantic_distance: number | null
  keyword_rank: number | null
  matched_by: string[]
}

export interface AnswerCitation {
  document_id: string
  filename: string
  chunk_id: string
  label: string
  excerpt: string
  rrf_score: number
}

export interface RetrievedSource {
  label: string
  document_id: string
  filename: string
  chunk_id: string
  chunk_text: string
  rrf_score: number
  semantic_distance: number | null
  keyword_rank: number | null
}

export interface AnswerResponse {
  answer: string
  abstained: boolean
  abstention_reason: string | null
  citations: AnswerCitation[]
  sources: RetrievedSource[]
  timings: {
    retrieval_ms?: number | null
    generation_ms?: number | null
  }
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY)
  } catch {
    return null
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token)
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY)
    }
  } catch {
    // Ignore storage quota/access errors.
  }
}

function parseErrorMessage(body: unknown, status: number): string {
  if (body && typeof body === 'object' && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail
    if (typeof detail === 'string' && detail.trim()) {
      return detail
    }
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) =>
          item && typeof item === 'object' && 'msg' in item && typeof item.msg === 'string'
            ? item.msg
            : null,
        )
        .filter((msg): msg is string => Boolean(msg))
      if (messages.length > 0) {
        return messages.join(' · ')
      }
    }
  }
  if (status === 401) return 'Invalid credentials or expired session.'
  if (status === 413) return 'File exceeds the 10 MB upload limit.'
  if (status === 503) return 'Service is temporarily unavailable.'
  return `Request failed (${status}).`
}

interface RequestOptions {
  method?: 'GET' | 'POST' | 'DELETE'
  body?: BodyInit | null
  json?: unknown
  token?: string | null
  emitUnauthorized?: boolean
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, json, emitUnauthorized = true } = options
  const token = options.token !== undefined ? options.token : getStoredToken()

  const headers = new Headers()
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let payload: BodyInit | undefined = body ?? undefined
  if (json !== undefined) {
    headers.set('Content-Type', 'application/json')
    payload = JSON.stringify(json)
  }

  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: payload,
    })
  } catch {
    throw new ApiError('Unable to reach the NEXUS API. Verify the backend is running.', 0)
  }

  if (response.status === 204) {
    return undefined as T
  }

  const contentType = response.headers.get('content-type') ?? ''
  let data: unknown = null
  if (contentType.includes('application/json')) {
    try {
      data = await response.json()
    } catch {
      data = null
    }
  }

  if (!response.ok) {
    if (response.status === 401 && emitUnauthorized) {
      window.dispatchEvent(new CustomEvent(UNAUTHORIZED_EVENT))
    }
    throw new ApiError(parseErrorMessage(data, response.status), response.status)
  }

  return data as T
}

export const api = {
  health(): Promise<HealthResponse> {
    return request<HealthResponse>('/health', { token: null, emitUnauthorized: false })
  },

  register(email: string, password: string): Promise<UserProfile> {
    return request<UserProfile>('/auth/register', {
      method: 'POST',
      json: { email, password },
      token: null,
      emitUnauthorized: false,
    })
  },

  async login(email: string, password: string): Promise<{ access_token: string; token_type: string }> {
    const form = new URLSearchParams()
    form.set('username', email)
    form.set('password', password)
    return request<{ access_token: string; token_type: string }>('/auth/login', {
      method: 'POST',
      body: form,
      token: null,
      emitUnauthorized: false,
    })
  },

  me(token?: string | null): Promise<UserProfile> {
    return request<UserProfile>('/auth/me', { token, emitUnauthorized: false })
  },

  listDocuments(): Promise<DocumentItem[]> {
    return request<DocumentItem[]>('/documents/')
  },

  uploadDocument(file: File): Promise<DocumentUploadResponse> {
    const form = new FormData()
    form.append('file', file)
    return request<DocumentUploadResponse>('/documents/', {
      method: 'POST',
      body: form,
    })
  },

  deleteDocument(documentId: string): Promise<void> {
    return request<void>(`/documents/${documentId}`, {
      method: 'DELETE',
    })
  },

  searchHybrid(query: string, topK: number): Promise<{ results: HybridSearchResult[] }> {
    return request<{ results: HybridSearchResult[] }>('/search/hybrid', {
      method: 'POST',
      json: { query, top_k: topK },
    })
  },

  searchSemantic(query: string, topK: number): Promise<{ results: SemanticSearchResult[] }> {
    return request<{ results: SemanticSearchResult[] }>('/search/semantic', {
      method: 'POST',
      json: { query, top_k: topK },
    })
  },

  ask(query: string, topK: number): Promise<AnswerResponse> {
    return request<AnswerResponse>('/answers', {
      method: 'POST',
      json: { query, top_k: topK },
    })
  },
}
