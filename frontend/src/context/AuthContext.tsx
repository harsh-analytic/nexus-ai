import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'
import {
  api,
  ApiError,
  getStoredToken,
  setStoredToken,
  UNAUTHORIZED_EVENT,
  type UserProfile,
} from '../lib/api'

interface AuthContextValue {
  user: UserProfile | null
  token: string | null
  initializing: boolean
  sessionNotice: string | null
  clearSessionNotice: () => void
  login: (email: string, password: string) => Promise<void>
  register: (email: string, password: string) => Promise<void>
  logout: () => void
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(() => getStoredToken())
  const [user, setUser] = useState<UserProfile | null>(null)
  const [initializing, setInitializing] = useState<boolean>(() => Boolean(getStoredToken()))
  const [sessionNotice, setSessionNotice] = useState<string | null>(null)

  const logout = useCallback(() => {
    setStoredToken(null)
    setToken(null)
    setUser(null)
  }, [])

  useEffect(() => {
    let active = true
    const stored = getStoredToken()
    if (!stored) {
      setInitializing(false)
      return
    }

    api
      .me(stored)
      .then((profile) => {
        if (!active) return
        setUser(profile)
        setToken(stored)
      })
      .catch((error: unknown) => {
        if (!active) return
        if (error instanceof ApiError && error.status === 401) {
          setSessionNotice('Your previous session expired. Please sign in again.')
        }
        setStoredToken(null)
        setToken(null)
        setUser(null)
      })
      .finally(() => {
        if (active) setInitializing(false)
      })

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    const handleUnauthorized = () => {
      setStoredToken(null)
      setToken(null)
      setUser(null)
      setSessionNotice('Your session expired. Please sign in again.')
    }
    window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized)
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized)
  }, [])

  const login = useCallback(async (email: string, password: string) => {
    setSessionNotice(null)
    const { access_token } = await api.login(email.trim(), password)
    setStoredToken(access_token)
    setToken(access_token)
    const profile = await api.me(access_token)
    setUser(profile)
  }, [])

  const register = useCallback(
    async (email: string, password: string) => {
      setSessionNotice(null)
      await api.register(email.trim(), password)
      await login(email.trim(), password)
    },
    [login],
  )

  const clearSessionNotice = useCallback(() => setSessionNotice(null), [])

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        initializing,
        sessionNotice,
        clearSessionNotice,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext)
  if (!value) {
    throw new Error('useAuth must be used inside AuthProvider')
  }
  return value
}
