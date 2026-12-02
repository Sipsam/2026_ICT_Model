import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect } from 'react'
import { api, ApiError, responseData, retryAfter, type Schema } from './api'
import { keys, refreshInspectionReads } from './query'

const storageKey = 'ict.latest-submission'
const uuid = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i
export const isSubmissionId = (id: string) => uuid.test(id)
export const statusPath = (id: string) => `/api/v1/inspection-submissions/${encodeURIComponent(id)}`
export const submissionLink = (id: string) =>
  `/inspection-management?submission=${encodeURIComponent(id)}`

export function lastSubmission() {
  try {
    return sessionStorage.getItem(storageKey) ?? ''
  } catch {
    return ''
  }
}

export async function submitImages(
  images: File[],
  details: Schema['SubmissionInput'],
  key: string,
  signal?: AbortSignal,
) {
  const result = await api.POST('/api/v1/inspection-submissions', {
    params: { header: { 'Idempotency-Key': key } },
    body: { images: images.map((image) => image.name), details: JSON.stringify(details) },
    bodySerializer: (body) => {
      const form = new FormData()
      images.forEach((image) => form.append('images', image))
      form.append('details', body.details)
      return form
    },
    signal,
  })
  const data = responseData(result)
  if (!isSubmissionId(data.id) || result.response.headers.get('Location') !== statusPath(data.id)) {
    throw new ApiError('서버가 반환한 제출 상태 주소를 확인할 수 없습니다.', 'invalid_response', 202)
  }
  // Persist only the public ID. A caller supplies the same key for a manual retry of the same request.
  try {
    sessionStorage.setItem(storageKey, data.id)
  } catch {
    /* URL recovery remains available. */
  }
  return {
    data,
    statusUrl: statusPath(data.id),
    pollAfter: Date.now() + (retryAfter(result.response.headers.get('Retry-After')) ?? 0),
  }
}

type Snapshot = Awaited<ReturnType<typeof submitImages>>

export function submissionInterval(
  snapshot?: Snapshot,
  error?: Error,
  updatedAt = Date.now(),
  now = Date.now(),
) {
  if (snapshot && snapshot.data.state !== 'running') return false
  if (
    error &&
    !(
      error instanceof ApiError &&
      (error.status === 429 || error.status === 503 || error.code === 'network_failure')
    )
  )
    return false
  const next =
    error instanceof ApiError ? updatedAt + (error.retryAfterMs ?? 0) : (snapshot?.pollAfter ?? 0)
  return Math.max(2500, next - now)
}

export function useSubmitImages() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      images,
      details,
      key,
    }: {
      images: File[]
      details: Schema['SubmissionInput']
      key: string
    }) => submitImages(images, details, key),
    onSuccess: (snapshot) => client.setQueryData(keys.submission(snapshot.data.id), snapshot),
  })
}

export function useSubmission(id: string) {
  const client = useQueryClient()
  const result = useQuery({
    queryKey: keys.submission(id),
    enabled: isSubmissionId(id),
    queryFn: async ({ signal }) => {
      const result = await api.GET('/api/v1/inspection-submissions/{id}', {
        params: { path: { id } },
        signal,
      })
      return {
        data: responseData(result),
        statusUrl: statusPath(id),
        pollAfter: Date.now() + (retryAfter(result.response.headers.get('Retry-After')) ?? 0),
      }
    },
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    staleTime: Infinity,
    refetchInterval: (query) =>
      submissionInterval(query.state.data, query.state.error ?? undefined, query.state.errorUpdatedAt),
  })
  const state = result.data?.data.state
  useEffect(() => {
    if (state && state !== 'running') void refreshInspectionReads(client)
  }, [state, client])
  return result
}
