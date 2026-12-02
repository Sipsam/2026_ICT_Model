import { cleanup, render, screen } from '@testing-library/react'
import { hashKey } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { InspectionTrend } from '../src/components/charts/charts'
import { JudgmentIndicator, ScoreDisplay } from '../src/components/common/presentation'
import { boxRect } from '../src/components/inspection/original-image'
import { DataTable } from '../src/components/tables/data-table'
import {
  api,
  downloadInspections,
  exportFilename,
  readiness,
  responseData,
  responseError,
  retryAfter,
  type Schema,
} from '../src/lib/api'
import { internalDestination } from '../src/lib/auth'
import { browserLocalTimestamp } from '../src/lib/forms'
import { keys, queryRetry } from '../src/lib/query'
import { statusPath, submissionInterval, submitImages } from '../src/lib/submission'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('HTTP transport', () => {
  it('maps only public errors and respects Retry-After', () => {
    const response = new Response(null, {
      status: 429,
      headers: { 'X-Request-ID': 'run-3', 'Retry-After': '3' },
    })
    const error = responseError(response, {
      error: { code: 'busy', message: 'The inspection API is busy. Retry later.' },
    })
    expect(error).toMatchObject({ status: 429, code: 'busy', requestId: 'run-3', retryAfterMs: 3000 })
    expect(error.message).toContain('busy')
    expect(queryRetry(0, error)).toBe(true)
    expect(queryRetry(2, error)).toBe(false)
    const hidden = responseError(new Response(null, { status: 500 }), {
      request_id: 'D:/private',
      error: { code: 'internal_error', message: 'Traceback D:/private' },
    })
    expect(hidden.message).not.toContain('private')
    expect(hidden.requestId).toBeUndefined()
    expect(retryAfter('Wed, 01 Jan 2025 00:00:02 GMT', Date.UTC(2025, 0, 1))).toBe(2000)
  })

  it('distinguishes invalid JSON, network failure and aborted requests', async () => {
    const get = vi.fn().mockImplementation(() => Promise.resolve(Response.json({ status: 'made up' })))
    vi.stubGlobal('fetch', get)
    await expect(api.GET('/health')).rejects.toMatchObject({ code: 'invalid_response' })
    get.mockRejectedValueOnce(new TypeError('network stack'))
    await expect(api.GET('/health')).rejects.toMatchObject({ code: 'network_failure' })
    const controller = new AbortController()
    const reason = new DOMException('Aborted', 'AbortError')
    controller.abort(reason)
    get.mockRejectedValueOnce(reason)
    await expect(api.GET('/health', { signal: controller.signal })).rejects.toMatchObject({
      name: 'AbortError',
    })
  })

  it('accepts valid JSON and rejects a missing required nullable field', async () => {
    const get = vi.fn().mockImplementation(() => Promise.resolve(Response.json({ status: 'ok' })))
    vi.stubGlobal('fetch', get)
    expect(responseData(await api.GET('/health'))).toEqual({ status: 'ok' })
    get.mockResolvedValueOnce(Response.json({ status: 'ready', bundle_id: null }))
    await expect(api.GET('/ready')).rejects.toMatchObject({ code: 'invalid_response' })
  })

  it('retains readiness at 503 and reads exports as binary', async () => {
    const notReady = { status: 'not_ready', bundle_id: null, error: 'bundle_not_ready' }
    const get = vi
      .fn()
      .mockResolvedValueOnce(Response.json(notReady, { status: 503 }))
      .mockResolvedValueOnce(
        new Response('id,judgment\n', { headers: { 'Content-Type': 'text/csv; charset=utf-8' } }),
      )
      .mockResolvedValueOnce(Response.json({ unexpected: true }))
    vi.stubGlobal('fetch', get)
    await expect(readiness()).resolves.toEqual(notReady)
    expect(await downloadInspections('csv', {})).toMatchObject({
      blob: { size: 12, type: 'text/csv;charset=utf-8' },
      filename: 'inspections.csv',
    })
    await expect(downloadInspections('xlsx', {})).rejects.toMatchObject({ code: 'invalid_response' })
  })

  it('accepts an empty response for a documented 204 authentication operation', async () => {
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(Response.json({ csrf_token: 'a'.repeat(64) }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetch)
    const result = await api.POST('/api/v1/auth/logout')
    expect(result.response.status).toBe(204)
    expect(fetch.mock.calls[1]?.[0].headers.get('X-CSRF-Token')).toBe('a'.repeat(64))
  })

  it('restores internal destinations and rejects cross-origin redirects', () => {
    expect(internalDestination('/results?state=normal#latest')).toBe('/results?state=normal#latest')
    expect(internalDestination('//outside.invalid')).toBe('/')
    expect(internalDestination('/\\outside.invalid')).toBe('/')
    expect(internalDestination('https://outside.invalid/results')).toBe('/')
  })

  it('uses safe UTF-8 export names and rejects path separators', () => {
    const name = '검사 이력.xlsx'
    expect(exportFilename(`attachment; filename*=UTF-8''${encodeURIComponent(name)}`, 'xlsx')).toBe(name)
    expect(exportFilename("attachment; filename*=UTF-8''..%2Fsample.csv", 'csv')).toBe('inspections.csv')
  })

  it('tracks an accepted submission with its existing idempotency key', async () => {
    const id = '11111111-2222-4333-8444-555555555555'
    const get = vi
      .fn()
      .mockResolvedValueOnce(Response.json({ csrf_token: 'a'.repeat(64) }))
      .mockResolvedValue(
        Response.json(
          {
            id,
            state: 'running',
            item_count: 1,
            completed_count: 0,
            items: [],
          },
          { status: 202, headers: { Location: statusPath(id), 'Retry-After': '4' } },
        ),
      )
    vi.stubGlobal('fetch', get)
    const details = {
      items: [{ inspected_at: '2025-01-01T12:00:00+09:00', product_code: 'A', process_code: 'B' }],
    }
    const snapshot = await submitImages([new File(['fixture'], 'synthetic.png')], details, 'same-key')
    expect(snapshot.statusUrl).toBe(statusPath(id))
    expect(get.mock.calls[1]?.[0].headers.get('Idempotency-Key')).toBe('same-key')
    expect(submissionInterval(snapshot)).toBeGreaterThan(2500)
    expect(sessionStorage.getItem('ict.latest-submission')).toBe(id)
    sessionStorage.clear()
  })
})

describe('shared components and state', () => {
  it('renders distinct model judgments, null and zero', () => {
    render(
      <>
        <JudgmentIndicator value="review_required" />
        <JudgmentIndicator value="inference_failed" />
        <ScoreDisplay value={null} />
        <ScoreDisplay value={0} kind="ratio" />
      </>,
    )
    expect(screen.getByText('재검토 필요')).toBeTruthy()
    expect(screen.getByText('추론 실패')).toBeTruthy()
    expect(screen.getByLabelText('값 없음').textContent).toBe('—')
    expect(screen.getByText('0%')).toBeTruthy()
  })
  it('renders table loading and empty states and an empty trend', () => {
    const view = render(<DataTable rows={[]} columns={[]} label="검사" empty="이력 없음" loading />)
    expect(screen.getByRole('status').textContent).toBe('검사 불러오는 중')
    view.rerender(
      <>
        <DataTable rows={[]} columns={[]} label="검사" empty="이력 없음" />
        <InspectionTrend items={[]} />
      </>,
    )
    expect(screen.getByText('이력 없음')).toBeTruthy()
    expect(screen.getByText('기간 내 검사 기록이 없습니다.')).toBeTruthy()
  })
  it('uses stable filter keys and stops polling for each server terminal state', () => {
    expect(hashKey(keys.dashboard({ product_code: 'A', process_code: 'B' }))).toBe(
      hashKey(keys.dashboard({ process_code: 'B', product_code: 'A' })),
    )
    expect(hashKey(keys.inspections({ cursor: 'forward' }))).not.toBe(hashKey(keys.inspections({})))
    for (const state of ['running', 'completed', 'interrupted'] as const) {
      const data: Schema['Submission'] = {
        id: 'fixture',
        state,
        completed_count: 0,
        item_count: 1,
        items: [],
      }
      expect(
        submissionInterval({ data, statusUrl: '/fixture', pollAfter: 9000 }, undefined, 0, 1000),
      ).toBe(state === 'running' ? 8000 : false)
    }
  })
  it('preserves original pixel edges and interprets a local date using its offset', () => {
    expect(boxRect([1.5, 6, 7, 19])).toEqual({ x: 1.5, y: 6, width: 5.5, height: 13 })
    expect(browserLocalTimestamp('2025-02-05T13:50')).toBe(new Date(2025, 1, 5, 13, 50).toISOString())
    expect(browserLocalTimestamp('2025-02-30T13:50')).toBeNull()
  })
})
