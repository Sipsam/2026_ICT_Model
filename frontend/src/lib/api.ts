import createClient from 'openapi-fetch'
import type { Middleware } from 'openapi-fetch'
import contract from '../types/api-contract.json'
import type { components, paths } from '../types/openapi'

const safeToken = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/
const messages: Record<string, (number | string)[]> = contract.errors
const responses: Record<string, Record<string, object | boolean>> = contract.responses

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status?: number,
    readonly requestId?: string,
    readonly retryAfterMs?: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

export function retryAfter(value: string | null, now = Date.now()) {
  if (!value) return undefined
  const delay = /^\d+$/.test(value) ? Number(value) * 1000 : Date.parse(value) - now
  return Number.isFinite(delay) ? Math.min(2_147_483_647, Math.max(0, delay)) : undefined
}

function requestId(response: Response, bodyId?: unknown) {
  const id = response.headers.get('X-Request-ID') ?? bodyId
  return typeof id === 'string' && safeToken.test(id) ? id : undefined
}

export function publicErrorMessage(error: { code: string; message: string }, fallback: string) {
  return Object.hasOwn(messages, error.code) && messages[error.code]?.[1] === error.message
    ? error.message
    : fallback
}

export function responseError(response: Response, body?: unknown) {
  const envelope = body as { request_id?: unknown; error?: { code?: unknown; message?: unknown } } | null
  const code = envelope?.error?.code
  const message = envelope?.error?.message
  return new ApiError(
    typeof code === 'string' && typeof message === 'string'
      ? publicErrorMessage({ code, message }, '서버 요청을 완료하지 못했습니다.')
      : '서버 요청을 완료하지 못했습니다.',
    typeof code === 'string' && safeToken.test(code) ? code : 'http_error',
    response.status,
    requestId(response, envelope?.request_id),
    retryAfter(response.headers.get('Retry-After')),
  )
}

export const sessionEvent = 'ict:session-ended'

let sessionAbort = new AbortController()

export function cancelSessionRequests() {
  sessionAbort.abort()
  sessionAbort = new AbortController()
}

let csrfRequest: Promise<string> | undefined

const transport: Middleware = {
  async onRequest({ request }) {
    if (['GET', 'HEAD', 'OPTIONS'].includes(request.method)) return
    csrfRequest ??= api
      .GET('/api/v1/auth/csrf')
      .then((result) => responseData(result).csrf_token)
      .finally(() => {
        csrfRequest = undefined
      })
    const token = await csrfRequest
    request.signal.throwIfAborted()
    request.headers.set('X-CSRF-Token', token)
  },
  onError({ error, request }) {
    if (request.signal.aborted || (error instanceof Error && error.name === 'AbortError')) throw error
    throw new ApiError('서버에 연결할 수 없습니다.', 'network_failure')
  },
  async onResponse({ response, request, schemaPath }) {
    if (response.status === 401 && !schemaPath.startsWith('/api/v1/auth/')) {
      window.dispatchEvent(new Event(sessionEvent))
    }
    if (response.status === 401 && schemaPath === '/api/v1/auth/me') {
      queueMicrotask(() => window.dispatchEvent(new Event(sessionEvent)))
    }
    const mime = response.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase() ?? ''
    const key = `${request.method} ${schemaPath} ${response.status}`
    const schema = responses[key]?.[mime]
    const invalid = () =>
      new ApiError(
        '서버 응답 형식을 확인할 수 없습니다.',
        'invalid_response',
        response.status,
        requestId(response),
        retryAfter(response.headers.get('Retry-After')),
      )
    if (!response.ok && !(schemaPath === '/ready' && response.status === 503)) {
      const body = mime === 'application/json' ? await response.json().catch(() => undefined) : undefined
      request.signal.throwIfAborted()
      throw responseError(response, body)
    }
    if (!schema) throw invalid()
    if (schema === true) return
    const [{ validBody }, body] = await Promise.all([
      import('./validate-response'),
      response
        .clone()
        .json()
        .catch(() => undefined),
    ])
    request.signal.throwIfAborted()
    if (!validBody(key, schema, body)) throw invalid()
  },
}

export const api = createClient<paths>({
  baseUrl: window.location.origin,
  fetch: async (request) => {
    const signal = AbortSignal.any([request.signal, sessionAbort.signal])
    const response = await globalThis.fetch(request, { cache: 'no-store', signal })
    signal.throwIfAborted()
    return response
  },
})
api.use(transport)

export function responseData<T>(result: { data?: T; response: Response }): T {
  if (result.data === undefined)
    throw new ApiError(
      '서버 응답이 비어 있습니다.',
      'invalid_response',
      result.response.status,
      requestId(result.response),
    )
  return result.data
}

export type Schema = components['schemas']
export type Filters = paths['/api/v1/dashboard']['get']['parameters']['query']
export type InspectionFilters = NonNullable<paths['/api/v1/inspections']['get']['parameters']['query']>

export function mebibytes(bytes: number | undefined) {
  if (bytes === undefined) return '—'
  if (bytes < 1048576) return `${Math.round(bytes / 10.24) / 100} KiB`
  return `${Math.round(bytes / 10485.76) / 100} MiB`
}

export async function readiness(signal?: AbortSignal) {
  const result = await api.GET('/ready', { signal })
  if (result.response.status === 503 && result.error) return result.error
  return responseData(result)
}

export function exportFilename(header: string | null, extension: 'csv' | 'xlsx') {
  let filename = header?.match(/(?:^|;)\s*filename="([^"]+)"/i)?.[1]
  const encoded = header?.match(/(?:^|;)\s*filename\*=UTF-8''([^;]+)/i)?.[1]
  if (encoded) {
    try {
      filename = decodeURIComponent(encoded)
    } catch {
      // Use the plain filename when the encoded parameter is malformed.
    }
  }
  return filename &&
    filename.length <= 128 &&
    /^[\p{L}\p{N} _.-]+$/u.test(filename) &&
    !filename.startsWith('.') &&
    filename.endsWith(`.${extension}`)
    ? filename
    : `inspections.${extension}`
}

export function downloadInspections(extension: 'csv' | 'xlsx', filters: Filters, signal?: AbortSignal) {
  return api
    .GET(extension === 'csv' ? '/api/v1/exports/inspections.csv' : '/api/v1/exports/inspections.xlsx', {
      params: { query: filters },
      parseAs: 'blob',
      signal,
    })
    .then((result) => ({
      blob: responseData(result),
      filename: exportFilename(result.response.headers.get('Content-Disposition'), extension),
    }))
}

export function inspectionImage(id: string) {
  return `/api/v1/inspections/${encodeURIComponent(id)}/image`
}

export function uploadImport(file: File, key: string, signal?: AbortSignal) {
  return api
    .POST('/api/v1/imports', {
      params: { header: { 'Idempotency-Key': key } },
      body: { file: file.name },
      bodySerializer: () => {
        const form = new FormData()
        form.append('file', file)
        return form
      },
      signal,
    })
    .then(responseData)
}
