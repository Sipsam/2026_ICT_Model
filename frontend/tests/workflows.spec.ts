import { expect, test, type APIRequestContext, type Page, type TestInfo } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { readFile } from 'node:fs/promises'
import type { Schema } from '../src/lib/api'
import { loginWorkflow } from './live-auth'

const mode = process.env.ICT_FRONTEND_WORKFLOW
const cpuReads = process.env.ICT_CPU_READS === '1'
test.use({ actionTimeout: 15_000 })
expect.configure({ timeout: 15_000 })
const fixture = fileURLToPath(new URL('./live-fixture.py', import.meta.url))
const python = process.env.ICT_FRONTEND_PYTHON ?? 'python'
const app = '/api/v1'
const screenshot = (page: Page, info: TestInfo, name: string) =>
  page.screenshot({
    path: info.outputPath(`${mode}-${name}.png`),
    fullPage: true,
  })
const nav = (page: Page, name: string) =>
  page.getByRole('navigation', { name: '주 메뉴' }).getByRole('link', { name, exact: true }).click()

async function exportRows(page: Page, info: TestInfo, extension: 'csv' | 'xlsx') {
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: `${extension.toUpperCase()} 다운로드` }).click(),
  ])
  expect(download.suggestedFilename()).toBe(`inspections.${extension}`)
  const path = info.outputPath(download.suggestedFilename())
  await download.saveAs(path)
  return JSON.parse(execFileSync(python, [fixture, 'records', path], { encoding: 'utf8' })) as Record<
    string,
    unknown
  >[]
}

async function measureReads(request: APIRequestContext, id: string, phase: string) {
  const endpoints = [
    '/health',
    '/ready',
    `${app}/system`,
    `${app}/inspection-submissions/${id}`,
    `${app}/dashboard`,
  ]
  return Promise.all(
    endpoints.map(async (path) => {
      const start = performance.now()
      let status: number | string
      try {
        status = (await request.get(path, { timeout: 5000 })).status()
      } catch {
        status = 'timeout/error'
      }
      return { phase, path: path.replace(id, '{id}'), status, ms: Math.round(performance.now() - start) }
    }),
  )
}

test('browser image inspection, review, persistence and filtered exports', async ({
  page,
  request,
  baseURL,
}, info) => {
  test.skip(
    cpuReads || (mode !== 'synthetic' && mode !== 'cpu'),
    'Needs a fresh isolated synthetic or CPU FastAPI instance.',
  )
  test.setTimeout(180_000)
  const real = mode === 'cpu'
  const integrated = Boolean(process.env.ICT_FRONTEND_INTEGRATED_PORT)
  const offOrigin: string[] = []
  page.on('request', (entry) => {
    const target = new URL(entry.url())
    if (['http:', 'https:'].includes(target.protocol) && target.origin !== new URL(baseURL!).origin)
      offOrigin.push(target.origin)
  })
  const image = real ? process.env.ICT_CPU_IMAGE : info.outputPath('input.png')
  if (!image) throw new Error('Set ICT_CPU_IMAGE to the verified development image.')
  if (!real) execFileSync(python, [fixture, 'image', image])
  expect((await request.get('/ready')).status()).toBe(200)
  expect(
    (await request.get(`${app}/system`, { headers: { Origin: 'https://untrusted.invalid' } })).status(),
  ).toBe(403)
  expect((await request.post(`${app}/products`, { data: {} })).status()).toBe(403)
  const origin = await loginWorkflow(page, request, baseURL!)
  await page.setViewportSize({ width: 1440, height: 960 })
  const entry = await page.goto('/')
  if (integrated) {
    expect(entry?.headers()['cache-control']).toBe('no-cache')
    const js = await page.locator('script[type=module]').getAttribute('src')
    const asset = await request.get(js!)
    expect(asset.headers()['cache-control']).toBe('public, max-age=31536000, immutable')
    expect((await request.get('/api/v1/system')).headers()['cache-control']).toBe('no-store')
  }
  await expect(page.getByText('조회 기간에 검사 기록이 없습니다.')).toBeVisible()
  await screenshot(page, info, 'empty-dashboard')

  await nav(page, '설정')
  for (const [label, code, name] of [
    ['제품', 'PCB', '워크플로 기판'],
    ['공정', 'SMT', '솔더 검사'],
  ]) {
    await page.getByRole('button', { name: `${label} 등록` }).click()
    await page.getByLabel(`${label} 코드`).fill(code!)
    await page.getByLabel(`${label} 이름`).fill(name!)
    await page.getByRole('button', { name: `${label} 저장` }).click()
    await expect(page.getByRole('status').filter({ hasText: `${name} 저장 완료` })).toBeVisible()
  }
  await screenshot(page, info, 'settings')

  await nav(page, '검사 관리')
  const picker = page.getByLabel('검사 이미지 선택')
  if (!real) {
    await picker.setInputFiles({
      name: 'no.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('invalid'),
    })
    await expect(page.getByRole('alert')).toContainText('JPEG/PNG')
  }
  await picker.setInputFiles(
    real
      ? image
      : [
          { name: 'valid.png', mimeType: 'image/png', buffer: await readFile(image) },
          { name: 'invalid.png', mimeType: 'image/png', buffer: Buffer.from('invalid PNG bytes') },
        ],
  )
  await page.getByLabel('제품', { exact: true }).selectOption('PCB')
  await page.getByLabel('공정', { exact: true }).selectOption('SMT')
  const local = await page.evaluate(() => {
    const now = new Date()
    return new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
  })
  await page.getByLabel(/검사 일시/).fill(local)
  await page.getByLabel('항목 1 출처 식별자 (선택)').fill('workflow-1')
  await screenshot(page, info, 'submission')
  const accepted = page.waitForResponse(
    (response) =>
      response.url().endsWith('/inspection-submissions') && response.request().method() === 'POST',
  )
  await page.getByRole('button', { name: '검사 제출', exact: true }).click()
  const response = await accepted
  expect(response.status()).toBe(202)
  const initial = (await response.json()) as Schema['Submission']
  expect(initial.state).toBe('running')
  expect(response.headers().location).toBe(`${app}/inspection-submissions/${initial.id}`)
  const during = real && integrated ? measureReads(request, initial.id, 'during') : undefined
  if (!real && integrated) {
    const busy = await request.post('/v1/predictions', { headers: origin })
    expect(busy.status()).toBe(429)
    expect((await busy.json()).error.code).toBe('busy')
  }
  await expect(page.getByText(/처리 중 · 처리/)).toBeVisible()
  await screenshot(page, info, 'running')
  await nav(page, '대시보드')
  await nav(page, '검사 관리')
  await page.reload()
  await expect(page.getByText(/처리 완료 · 처리/)).toBeVisible({ timeout: 150_000 })
  if (during) {
    const reads = [...(await during), ...(await measureReads(request, initial.id, 'after'))]
    console.log(JSON.stringify({ inference_reads: reads }))
    expect(reads.every((read) => read.status === 200)).toBeTruthy()
  }
  if (!real) await expect(page.getByText('unsupported_image_format', { exact: false })).toBeVisible()
  const status = (await (
    await request.get(`${app}/inspection-submissions/${initial.id}`)
  ).json()) as Schema['Submission']
  expect(status.items).toHaveLength(real ? 1 : 2)
  const inspectionId = status.items[0]?.inspection_id
  expect(inspectionId).toBeTruthy()
  const path = `${app}/inspections/${inspectionId}`
  const before = (await (await request.get(path)).json()) as Schema['InspectionDetail']
  expect(before.ai_evidence?.objects.length).toBeGreaterThan(0)
  const original = await request.get(`${path}/image`)
  expect(original.ok()).toBeTruthy()
  expect(original.headers()['cache-control']).toBe('no-store')
  await page.getByRole('link', { name: '검사 상세', exact: true }).click()
  await page.getByRole('button', { name: '영역 1', exact: true }).click()
  await expect(page.locator('.roi-frame svg .roi-box').first()).toBeVisible()
  await expect(page.getByRole('heading', { name: '영역 1 판정 근거' })).toBeVisible()
  await screenshot(page, info, 'result-roi')

  await page.getByLabel('최종 판정', { exact: true }).selectOption('normal')
  await page.getByLabel('검토 메모').fill(`${mode} workflow verification`)
  if (!real) {
    const conflict = await request.post(`${path}/reviews`, {
      headers: origin,
      data: { expected_revision: 0, final_judgment: 'normal', note: 'Synthetic concurrent review' },
    })
    expect(conflict.status()).toBe(201)
  }
  await page.getByLabel('최종 판정을 새 검토 이력으로 저장합니다.').check()
  await page.getByRole('button', { name: '검토 저장' }).click()
  if (!real) {
    await expect(page.getByText('다른 담당자가 먼저 저장했습니다. 최신 검토 이력을 확인하세요.')).toBeVisible()
    await expect(page.getByText('409 · review_conflict')).toBeHidden()
    await expect(page.getByLabel('검토 메모')).toHaveValue('synthetic workflow verification')
    await page.getByRole('button', { name: '리비전 1 기준으로 계속' }).click()
    await page.getByLabel('최종 판정을 새 검토 이력으로 저장합니다.').check()
    await page.getByRole('button', { name: '검토 저장' }).click()
  }
  await expect(
    page.getByRole('status').filter({ hasText: `검토 리비전 ${real ? 1 : 2} 저장` }),
  ).toBeVisible()
  const after = (await (await request.get(path)).json()) as Schema['InspectionDetail']
  expect(after.ai_evidence).toEqual(before.ai_evidence)
  expect(after.human_final_judgment).toBe('normal')
  const reviews = await request.get(`${path}/reviews`)
  expect((await reviews.json()).items).toHaveLength(real ? 1 : 2)
  await screenshot(page, info, 'review')

  await nav(page, '데이터 관리')
  await page.getByLabel('제품', { exact: true }).selectOption('PCB')
  await page.getByLabel('데이터 출처').selectOption('direct_image')
  await page.getByRole('button', { name: '필터 적용' }).click()
  await expect(page.getByRole('link', { name: inspectionId!.slice(0, 8) })).toBeVisible()
  await screenshot(page, info, 'history')
  for (const extension of ['csv', 'xlsx'] as const) {
    const rows = await exportRows(page, info, extension)
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({
      inspection_id: inspectionId,
      source_id: 'workflow-1',
      source_kind: 'direct_image',
      human_final_judgment: 'normal',
    })
  }
  await verifyViews(page, info, after)
  expect(offOrigin).toEqual([])
  if (!real) {
    await page.setViewportSize({ width: 1440, height: 960 })
    await page.goto('/settings')
    await page.getByRole('button', { name: '워크플로 기판 수정' }).click()
    await page.getByLabel('제품 이름').fill('워크플로 기판 보관')
    await page.getByLabel('활성 항목').uncheck()
    page.once('dialog', (dialog) => dialog.accept())
    await page.getByRole('button', { name: '제품 저장' }).click()
    await expect(page.getByText('PCB · 비활성')).toBeVisible()
    await nav(page, '검사 관리')
    await expect(page.getByRole('option', { name: /워크플로 기판/ })).toHaveCount(0)
    await page.goto(`/results/${inspectionId}`)
    await expect(page.getByText('워크플로 기판 보관 · 솔더 검사')).toBeVisible()
  }
  console.log(
    JSON.stringify({
      mode,
      judgment: before.ai_judgment,
      execution: before.execution_status,
      elapsed_ms: before.inference_elapsed_ms,
      rois: before.ai_evidence?.objects.length,
      review_revision: after.review_revision,
    }),
  )
})

async function verifyViews(page: Page, info: TestInfo, row: Schema['InspectionSummary']) {
  await page.goto('/')
  await expect(page.locator('.kpi').first().locator('strong')).toHaveText('1', { timeout: 20_000 })
  await expect(page.locator('.recent-images .roi-box').first()).toBeVisible()
  if (
    row.execution_status === 'complete' &&
    (row.ai_judgment === 'defective' || row.ai_judgment === 'normal')
  ) {
    const matches = row.ai_judgment === row.human_final_judgment ? 1 : 0
    await expect(page.getByText(`${matches} / 1쌍 일치 · 표본 1건`)).toBeVisible()
  }
  await page.getByLabel('제품', { exact: true }).selectOption('PCB')
  await page.getByLabel('기간', { exact: true }).selectOption('7')
  await expect(page.locator('.kpi').first().locator('strong')).toHaveText('1')
  await screenshot(page, info, 'dashboard')
  await nav(page, '통계 분석')
  await expect(page.getByText(/검사 1건 · 검토 적체 0건/)).toBeVisible({ timeout: 20_000 })
  await screenshot(page, info, 'analytics')
  await nav(page, '모델 관리')
  await expect(page.getByText('모델 준비됨', { exact: true })).toBeVisible()
  await screenshot(page, info, 'models')
  await nav(page, '불량 유형 관리')
  await expect(page.getByRole('link', { name: '냉납' })).toBeVisible()
  await screenshot(page, info, 'taxonomy')
  for (const width of [1280, 1024, 390]) {
    await page.setViewportSize({ width, height: 900 })
    for (const path of [
      '/inspection-management',
      `/results/${row.id}`,
      '/data-management',
      '/analytics',
      '/settings',
    ]) {
      await page.goto(path)
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(width)
    }
  }
}

test('integrated browser restores a submission interrupted on server startup', async ({
  page,
  request,
  baseURL,
}) => {
  test.skip(mode !== 'synthetic' || !process.env.ICT_FRONTEND_INTEGRATED_PORT)
  await loginWorkflow(page, request, baseURL!)
  const id = '85e57c71-b482-4ccf-b204-8b84d48bcb9d'
  const submission = await request.get(`${app}/inspection-submissions/${id}`)
  expect((await submission.json()).state).toBe('interrupted')
  await page.goto(`/inspection-management?submission=${id}`)
  await expect(page.getByText(/중단됨 · 처리/)).toBeVisible()
  await page.reload()
  await expect(page.getByText(/중단됨 · 처리/)).toBeVisible()
})

test('Windows CPU stored inspection and aggregate views', async ({ page, request, baseURL }, info) => {
  test.skip(mode !== 'cpu' || !cpuReads, 'Optional read-only recheck against the CPU workflow database.')
  test.setTimeout(90_000)
  await loginWorkflow(page, request, baseURL!)
  const { items } = (await (
    await request.get(`${app}/inspections`, { params: { source_kind: 'direct_image' } })
  ).json()) as { items: Schema['InspectionSummary'][] }
  expect(items).toHaveLength(1)
  const row = items[0]!
  expect(row.review_revision).toBe(1)
  await page.setViewportSize({ width: 1440, height: 960 })
  await verifyViews(page, info, row)
})

test('live CSV and XLSX mapping, validation, duplicates and filtered downloads', async ({
  page,
  request,
  baseURL,
}, info) => {
  test.skip(mode !== 'synthetic', 'Needs the synthetic predictor isolated FastAPI instance.')
  test.setTimeout(90_000)
  const origin = await loginWorkflow(page, request, baseURL!)
  const stamp = new Date().toISOString()
  const baseline = (await (await request.get(`${app}/dashboard`)).json()) as Schema['Dashboard']
  for (const [kind, code] of [
    ['products', 'PCB'],
    ['processes', 'SMT'],
  ] as const) {
    const { items } = (await (await request.get(`${app}/${kind}`)).json()) as {
      items: Schema['Metadata'][]
    }
    if (!items.some((item) => item.code === code)) {
      expect(
        (await request.post(`${app}/${kind}`, { headers: origin, data: { code, name: code } })).status(),
      ).toBe(201)
    }
  }
  const csv = Buffer.from(
    `\uFEFFPart,Time,Stage,Verdict,Type,Source\nPCB,${stamp},SMT,NG,BRIDGE,csv-1\nPCB,${stamp},SMT,NG,BRIDGE,csv-1\nPCB,${stamp},SMT,OK,,csv-2\n`,
  )
  const xlsx = info.outputPath('source.xlsx')
  execFileSync(python, [fixture, 'xlsx', xlsx, stamp])
  await page.setViewportSize({ width: 1440, height: 960 })
  const invalid = await request.post(`${app}/imports`, {
    headers: { ...origin, 'Idempotency-Key': 'invalid-spreadsheet-fixture' },
    multipart: {
      file: {
        name: 'invalid.xlsx',
        mimeType: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        buffer: Buffer.from('invalid workbook'),
      },
    },
  })
  expect(invalid.status()).toBe(422)
  expect((await invalid.json()).error.code).toBe('invalid_spreadsheet')
  for (const extension of ['csv', 'xlsx'] as const) {
    await page.goto('/data-import')
    await page
      .getByLabel('검사 데이터 파일')
      .setInputFiles(
        extension === 'csv' ? { name: 'source.csv', mimeType: 'text/csv', buffer: csv } : xlsx,
      )
    await page.getByRole('button', { name: '파일 업로드' }).click()
    if (extension === 'xlsx') await page.getByLabel('시트', { exact: true }).selectOption('Inspection')
    await expect(page.getByRole('columnheader', { name: 'Part' })).toBeVisible()
    await page.getByLabel('출처 이름 (중복 확인 기준)').fill(`synthetic-${extension}`)
    for (const [index, name] of [
      '제품 코드',
      '검사 일시',
      '검사 공정',
      '판정',
      '불량 유형',
      '출처 식별자',
    ].entries())
      await page
        .getByLabel(`${name} (${index === 5 ? '선택' : '필수'})`, { exact: true })
        .selectOption(String(index))
    await page.getByRole('button', { name: '매핑 검증' }).click()
    await expect(page.getByRole('region', { name: '행별 검증 오류' })).toBeVisible()
    await expect(page.getByRole('button', { name: '가져오기 확정' })).toHaveCount(0)
    await screenshot(page, info, `${extension}-errors`)
    await page.getByRole('button', { name: '표본의 판정 값 추가' }).click()
    await page.getByLabel('판정 표준 값 1').selectOption('defective')
    if (extension === 'csv') await page.getByLabel('판정 표준 값 2').selectOption('normal')
    await page.getByRole('button', { name: '표본의 불량 유형 값 추가' }).click()
    await page.getByLabel('불량 유형 표준 값 1').selectOption('short')
    await screenshot(page, info, `${extension}-mapping`)
    await page.getByRole('button', { name: '매핑 검증' }).click()
    await expect(
      page.getByRole('status').filter({
        hasText:
          extension === 'csv' ? '유효 신규 2행 · 오류 0행 · 동일 중복 1행' : '유효 신규 1행 · 오류 0행',
      }),
    ).toBeVisible()
    await screenshot(page, info, `${extension}-validation`)
    if (extension === 'xlsx') {
      const job = new URL(page.url()).searchParams.get('job')
      const newer = await request.post(`${app}/imports/${job}/preview`, {
        headers: origin,
        data: {
          sheet: 'Inspection',
          columns: {
            product_code: 0,
            inspected_at: 1,
            process_code: 2,
            judgment: 3,
            defect_type: 4,
            source_id: 5,
          },
          judgment_values: { NG: 'defective' },
          defect_values: { BRIDGE: 'short' },
          source_namespace: 'synthetic-other-plan',
          timezone: 'Asia/Seoul',
        },
      })
      expect(newer.status()).toBe(200)
      expect(((await newer.json()) as Schema['ImportPreview']).plan_id).toBeTruthy()
      await page.getByLabel(/검증된 계획의 신규 행을 저장/).check()
      await page.getByRole('button', { name: '가져오기 확정' }).click()
      await expect(page.getByText('검증 계획이 만료되었거나 변경되었습니다. 다시 검증한 뒤 확정하세요.')).toBeVisible()
      await expect(page.getByText('409 · plan_conflict')).toBeHidden()
      await page.getByRole('button', { name: '매핑 검증' }).click()
      await expect(page.getByRole('status').filter({ hasText: '확정 가능 1행' })).toBeVisible()
    }
    await page.getByLabel(/검증된 계획의 신규 행을 저장/).check()
    await page.getByRole('button', { name: '가져오기 확정' }).click()
    await expect(
      page
        .getByRole('status')
        .filter({ hasText: extension === 'csv' ? '저장 2건 · 동일 중복 건너뜀 1건' : '저장 1건' }),
    ).toBeVisible()
  }
  const first = await request.get(`${app}/inspections?source_kind=spreadsheet&limit=1`)
  const firstPage = await first.json()
  expect(firstPage.items).toHaveLength(1)
  expect(firstPage.next_cursor).toBeTruthy()
  const next = await request.get(`${app}/inspections`, {
    params: { source_kind: 'spreadsheet', limit: 1, cursor: firstPage.next_cursor },
  })
  const nextPage = await next.json()
  expect(nextPage.items).toHaveLength(1)
  expect(nextPage.items[0].id).not.toBe(firstPage.items[0].id)
  await page.getByRole('link', { name: '외부 가져오기 검사 이력' }).click()
  await expect(page.getByRole('cell', { name: '외부 가져오기', exact: true })).toHaveCount(3)
  await page.getByRole('region', { name: '검사 이력' }).getByRole('link').first().click()
  await expect(page.getByText('원본 이미지가 없습니다.')).toBeVisible()
  await expect(page.getByText('가져오기 원본')).toBeVisible()
  await page.goto('/data-management?source_kind=spreadsheet&defect_type=short')
  for (const extension of ['csv', 'xlsx'] as const) {
    const rows = await exportRows(page, info, extension)
    expect(rows.map((row) => row.source_id).sort()).toEqual(['csv-1', 'xlsx-1'])
    for (const row of rows)
      expect(row).toMatchObject({
        source_kind: 'spreadsheet',
        external_judgment: 'defective',
        external_defect_type: 'short',
      })
  }
  await nav(page, '대시보드')
  await expect(page.locator('.kpi').first().locator('strong')).toHaveText(
    String(baseline.summary.total + 3),
  )
  await nav(page, '통계 분석')
  await expect(page.getByText(`검사 ${baseline.summary.total + 3}건 · 검토 적체 0건`)).toBeVisible()
  await expect(
    page.getByRole('region', { name: '반복 발생' }).getByRole('cell', { name: '쇼트' }),
  ).toBeVisible()
  await page.setViewportSize({ width: 390, height: 800 })
  await page.goto('/data-import')
  await expect(page.getByLabel('검사 데이터 파일')).toBeVisible()
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
})
