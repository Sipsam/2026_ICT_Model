import { useQuery } from '@tanstack/react-query'
import { api, ApiError, cancelSessionRequests, responseData, sessionEvent, type Schema } from './api'
import { queryClient } from './query'
import { clearSubmission, lastSubmission } from './submission'

export type Role = NonNullable<Schema['PublicAccount']['role']>

export const roles: Record<Role, string> = {
  admin: '관리자',
  reviewer: '품질담당자',
  operator: '검사 운영자',
  viewer: '조회 전용',
}
export const statuses: Record<Schema['PublicAccount']['status'], string> = {
  pending: '승인 대기',
  active: '활성',
  rejected: '승인 거절',
  disabled: '비활성',
}

const allowed = {
  submit: ['admin', 'reviewer', 'operator'],
  import: ['admin', 'operator'],
  review: ['admin', 'reviewer'],
  admin: ['admin'],
} satisfies Record<string, Role[]>

const sessionKey = ['auth', 'me']
const channel = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('ict-session') : null

export function useAccount() {
  return useQuery({
    queryKey: sessionKey,
    queryFn: async ({ signal }) => {
      try {
        return responseData(await api.GET('/api/v1/auth/me', { signal }))
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) return null
        throw error
      }
    },
    retry: false,
    staleTime: 10_000,
    refetchInterval: 30_000,
    refetchOnWindowFocus: true,
  })
}

export function permits(role: Role | null | undefined, permission: keyof typeof allowed) {
  return !!role && (allowed[permission] as Role[]).includes(role)
}

export function usePermission(permission: keyof typeof allowed) {
  return permits(useAccount().data?.role, permission)
}

export function setAccount(account: Schema['SignedIn'] | null, broadcast = true) {
  cancelSessionRequests()
  void queryClient.cancelQueries()
  queryClient.clear()
  clearSubmission(lastSubmission())
  queryClient.setQueryData(sessionKey, account)
  if (broadcast) channel?.postMessage('changed')
}

export function watchSession() {
  const lost = () => {
    if (queryClient.getQueryData(sessionKey)) setAccount(null, false)
  }
  const changed = () => {
    setAccount(null, false)
    void queryClient.invalidateQueries({ queryKey: sessionKey })
  }
  const restored = (event: PageTransitionEvent) => {
    if (event.persisted) changed()
  }
  window.addEventListener('pageshow', restored)
  window.addEventListener(sessionEvent, lost)
  channel?.addEventListener('message', changed)
  return () => {
    window.removeEventListener('pageshow', restored)
    window.removeEventListener(sessionEvent, lost)
    channel?.removeEventListener('message', changed)
  }
}

export async function signOut() {
  try {
    await api.POST('/api/v1/auth/logout')
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 401) throw error
  }
  setAccount(null)
}

export function internalDestination(value: unknown): string {
  if (typeof value !== 'string' || !value.startsWith('/') || value.startsWith('//')) return '/'
  try {
    const url = new URL(value, window.location.origin)
    if (
      url.origin === window.location.origin &&
      !/^\/(?:login|register|pending-approval)(?:\/|$)/.test(url.pathname)
    )
      return url.pathname + url.search + url.hash
  } catch {
    // Return to the dashboard when there is no valid internal path.
  }
  return '/'
}
