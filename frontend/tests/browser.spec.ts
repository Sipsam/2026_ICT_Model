import { expect, test, type Page } from '@playwright/test'
import { fileURLToPath } from 'node:url'
import { loginWorkflow } from './live-auth'
import { dashboard, detail, id, metadata, signedIn, summaryRow, system } from './synthetic'

const imageFixture = fileURLToPath(new URL('./synthetic-exif.jpg', import.meta.url))
const pcbFixture = fileURLToPath(new URL('./synthetic-pcb.png', import.meta.url))

async function fixture(page: Page) {
  await page.route('**/api/v1/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    if (/\/inspections\/[^/]+\/image$/.test(path)) {
      const detailView = new URL(page.url()).pathname.startsWith('/results/')
      return route.fulfill({ path: detailView ? imageFixture : pcbFixture })
    }
    const responses: Record<string, unknown> = {
      '/api/v1/auth/me': signedIn,
      '/api/v1/auth/csrf': { csrf_token: 'a'.repeat(64) },
      '/api/v1/system': system,
      '/api/v1/dashboard': dashboard,
      '/api/v1/products': { items: [metadata], next_cursor: null },
      '/api/v1/processes': { items: [], next_cursor: null },
      '/api/v1/inspections': { items: [summaryRow], next_cursor: null },
      [`/api/v1/inspections/${id}`]: detail,
      '/api/v1/defect-types': dashboard.distribution,
      '/api/v1/analytics': {
        by_product: [],
        by_process: [],
        defect_trend: [],
        recurrence: [],
        volume: [],
        review_backlog: 0,
        ai_human_agreement: dashboard.summary.ai_human_agreement,
      },
    }
    if (Object.hasOwn(responses, path)) return route.fulfill({ json: responses[path] })
    return route.fulfill({ status: 404 })
  })
  await page.route('**/v1/models', (route) =>
    route.fulfill({
      json: {
        schema_version: 1,
        bundle_id: system.model.bundle_id,
        engine: 'synthetic',
        profile_identity: system.model.bundle_id,
        models: {},
        shared_protocol_verified: false,
        research_only: true,
        deployment_eligible: false,
      },
    }),
  )
}

test('synthetic dashboard at desktop and compact widths', async ({ page }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  await fixture(page)
  await page.setViewportSize({ width: 1440, height: 960 })
  await page.goto('/')
  await expect(page.getByRole('heading', { name: /외관불량 판정 대시보드/ })).toBeVisible()
  await expect(
    page.getByRole('navigation', { name: '주 메뉴' }).getByRole('link', { name: '대시보드' }),
  ).toHaveAttribute('aria-current', 'page')
  await expect(page.getByText('비교 가능한 판정 쌍 없음')).toBeVisible()
  await expect(page.getByText('연결됨')).toBeVisible()
  const side = page.locator('.sidebar')
  expect((await side.boundingBox())?.width).toBe(208)
  expect(await page.locator('main').evaluate((main) => getComputedStyle(main).paddingLeft)).toBe('24px')
  expect(await page.locator('main').evaluate((main) => getComputedStyle(main).fontFamily)).toContain(
    'Malgun Gothic',
  )
  const contrast = await page.evaluate(() => {
    const style = getComputedStyle(document.documentElement)
    function luminance(color: string) {
      const channels = color.replace(/^#([\da-f])([\da-f])([\da-f])$/i, '#$1$1$2$2$3$3').match(/\w\w/g)
      if (channels?.length !== 3) throw new Error(`Missing RGB color ${color}`)
      const [r = 0, g = 0, b = 0] = channels.map((channel) => {
        const value = parseInt(channel, 16) / 255
        return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
      })
      return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }
    const pairs = [
      ['text', 'canvas'],
      ['text', 'surface'],
      ['muted', 'canvas'],
      ['muted', 'surface'],
      ['sidebar-text', 'sidebar'],
      ['surface', 'sidebar-active'],
      ['surface', 'primary'],
      ['normal', 'normal-bg'],
      ['defective', 'defective-bg'],
      ['review', 'review-bg'],
      ['neutral', 'neutral-bg'],
    ]
    return pairs.map(([a, b]) => {
      const first = luminance(style.getPropertyValue(`--color-${a}`))
      const second = luminance(style.getPropertyValue(`--color-${b}`))
      return (Math.max(first, second) + 0.05) / (Math.min(first, second) + 0.05)
    })
  })
  expect(Math.min(...contrast)).toBeGreaterThanOrEqual(4.5)
  const first = await page.locator('.span-7').boundingBox()
  const second = await page.locator('.dashboard-grid .span-5').first().boundingBox()
  expect(first?.y).toBe(second?.y)
  expect(first?.width).toBeGreaterThan(second?.width ?? 0)

  for (const width of [1440, 1280, 1024, 390]) {
    await page.setViewportSize({ width, height: 960 })
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(width)
    await expect
      .poll(async () => (await page.locator('.recharts-surface').first().boundingBox())?.width ?? 0)
      .toBeGreaterThan(100)
    if (width === 390) {
      const distribution = page.getByRole('region', { name: '유형별 집계', exact: true })
      expect(await distribution.evaluate((region) => region.scrollWidth)).toBe(
        await distribution.evaluate((region) => region.clientWidth),
      )
    }
    await page.screenshot({
      fullPage: true,
      path: testInfo.outputPath(`synthetic-dashboard-${width}.png`),
    })
  }
  expect(errors).toEqual([])
})

test('all nine routes, active link, detail, not found and keyboard drawer', async ({ page }) => {
  await fixture(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: '주 메뉴' })
  await expect(nav.getByRole('link')).toHaveCount(9)
  for (const title of [
    '검사 관리',
    '데이터 입력',
    '검사 결과',
    '불량 유형 관리',
    '데이터 관리',
    '모델 관리',
    '통계 분석',
    '설정',
  ]) {
    const link = nav.getByRole('link', { name: title, exact: true })
    await link.click()
    await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
    await expect(link).toHaveAttribute('aria-current', 'page')
  }
  await nav.getByRole('link', { name: '검사 결과' }).click()
  await page.getByRole('link', { name: id.slice(0, 8) }).click()
  await expect(page.getByRole('heading', { name: '검사 상세' })).toBeVisible()
  await expect(nav.getByRole('link', { name: '검사 결과' })).toHaveAttribute('aria-current', 'page')
  const missing = await page.goto('/undefined-route')
  if (process.env.ICT_FRONTEND_INTEGRATED_PORT) {
    if (!missing) throw new Error('The unregistered route did not return an HTTP response.')
    expect(missing.status()).toBe(404)
    expect((await missing.json()).error.code).toBe('not_found')
    await page.goto(`/results/${id}`)
    await page.reload()
    await expect(page.getByRole('heading', { name: '검사 상세' })).toBeVisible()
  } else {
    await expect(page.getByRole('heading', { name: '페이지를 찾을 수 없습니다' })).toBeVisible()
  }
  await page.setViewportSize({ width: 390, height: 800 })
  const trigger = page.getByRole('button', { name: '메뉴', exact: true })
  await trigger.focus()
  await expect(trigger).toBeFocused()
  expect(await trigger.evaluate((button) => getComputedStyle(button).outlineWidth)).toBe('2px')
  await page.keyboard.press('Enter')
  const drawer = page.getByRole('dialog', { name: '품질검사 시스템 메뉴' })
  await expect(drawer).toBeVisible()
  for (let n = 0; n < 13; n++) {
    await page.keyboard.press('Tab')
    expect(await drawer.evaluate((dialog) => dialog.contains(document.activeElement))).toBe(true)
  }
  await page.keyboard.press('Escape')
  await expect(drawer).toBeHidden()
  await expect(trigger).toBeFocused()
  await page.keyboard.press('Enter')
  await drawer.getByRole('link', { name: '대시보드' }).click()
  await expect(drawer).toBeHidden()
  const upload = page.getByRole('button', { name: '업로드' })
  await upload.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('menuitem', { name: 'CSV / Excel' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(upload).toBeFocused()
})

test('synthetic EXIF orientation keeps original pixels under the ROI', async ({ page }, testInfo) => {
  await fixture(page)
  await page.goto(`/results/${id}`)
  await expect(page.getByText('연구용 정상 후보')).toBeVisible()
  await expect(page.getByText('유형 미확정 이상').first()).toBeVisible()
  const frame = page.locator('.roi-frame')
  const box = frame.locator('.roi-box')
  await expect(box).toHaveAttribute('x', '10')
  await expect(frame.locator('svg')).toHaveAttribute('viewBox', '0 0 120 60')
  const bounds = await frame.boundingBox()
  const origin = await box.evaluate((element) => {
    const rect = element as SVGRectElement
    const point = new DOMPoint(rect.x.baseVal.value, rect.y.baseVal.value)
    const screen = point.matrixTransform(rect.getScreenCTM()!)
    return { x: screen.x, y: screen.y }
  })
  expect(bounds).not.toBeNull()
  expect(origin.x).toBeCloseTo(bounds!.x + (bounds!.width * 10) / 120, 0)
  expect(origin.y).toBeCloseTo(bounds!.y + (bounds!.height * 8) / 60, 0)
  const png = await frame.screenshot({ path: testInfo.outputPath('synthetic-exif-roi.png') })
  const [left, right] = await page.evaluate(async (encoded) => {
    const image = new Image()
    image.src = `data:image/png;base64,${encoded}`
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const context = canvas.getContext('2d')!
    context.drawImage(image, 0, 0)
    return [0.2, 0.8].map((ratio) =>
      Array.from(
        context.getImageData(Math.floor(image.width * ratio), Math.floor(image.height * 0.8), 1, 1).data,
      ),
    )
  }, png.toString('base64'))
  expect(left?.[0]).toBeGreaterThan(190)
  expect(left?.[2]).toBeLessThan(60)
  expect(right?.[2]).toBeGreaterThan(190)
  expect(right?.[0]).toBeLessThan(60)

  const row = page.getByRole('button', { name: '영역 1' })
  const cells = page.getByRole('row').filter({ has: row }).getByRole('cell')
  await expect(cells.nth(1)).toHaveText('유형 미확정 이상')
  await expect(cells.nth(2)).toHaveText('10, 8, 46, 33')
  await row.focus()
  await expect(row).toHaveAttribute('aria-pressed', 'true')
  await expect(frame.locator('.crop-box')).toHaveAttribute('x', '8')
  await expect(frame.locator('[data-active="true"] .roi-box')).toHaveCSS('stroke', 'rgb(89, 221, 255)')
  const evidence = page.getByRole('region', { name: '영역 1 판정 근거' })
  const explanation = '이상 근거가 기준을 넘었으며 불량 유형은 미확정입니다.'
  await expect(evidence.getByText(explanation)).toBeVisible()
  await expect(evidence.getByText('unknown_anomaly', { exact: true })).toBeVisible()
  await expect(page.getByRole('definition').filter({ hasText: explanation })).toBeVisible()
})

test('submission reload polls a running job and stops on interrupted', async ({ page }) => {
  await fixture(page)
  await page.clock.install()
  let requests = 0
  let interrupted = false
  await page.route(`**/api/v1/inspection-submissions/${id}`, (route) => {
    requests++
    return route.fulfill({
      json: {
        id,
        state: interrupted ? 'interrupted' : 'running',
        item_count: 2,
        completed_count: 1,
        items: [{ index: 0, inspection_id: id, error: null }],
      },
    })
  })
  await page.goto(`/inspection-management?submission=${id}`)
  await expect(page.getByText('처리 중 · 처리 1 / 2건')).toBeVisible()
  interrupted = true
  await expect(page.getByText('중단됨 · 처리 1 / 2건')).toBeVisible({ timeout: 8000 })
  await expect(page.getByRole('link', { name: '검사 상세' })).toHaveAttribute('href', `/results/${id}`)
  await page.reload()
  await expect(page.getByText('중단됨 · 처리 1 / 2건')).toBeVisible()
  const terminalRequestCount = requests
  await page.clock.runFor(5500)
  expect(requests).toBe(terminalRequestCount)
})

test('busy responses delay manual submission retries and preserve the key', async ({ page }) => {
  await fixture(page)
  await page.clock.install()
  await page.route('**/api/v1/system', (route) =>
    route.fulfill({
      json: {
        ...system,
        limits: {
          max_batch_size: 2,
          max_image_bytes: 1_000_000,
          max_request_bytes: 2_000_000,
          max_dimension: 1000,
          max_image_pixels: 1_000_000,
        },
      },
    }),
  )
  await page.route('**/api/v1/processes?**', (route) =>
    route.fulfill({ json: { items: [metadata], next_cursor: null } }),
  )
  const keys: (string | undefined)[] = []
  await page.route('**/api/v1/inspection-submissions', (route) => {
    keys.push(route.request().headers()['idempotency-key'])
    return route.fulfill({
      status: 429,
      headers: { 'Retry-After': '8' },
      json: {
        request_id: 'fixture-busy',
        error: { code: 'busy', message: 'The inspection API is busy. Retry later.' },
      },
    })
  })
  await page.goto('/inspection-management')
  await page.getByLabel('검사 이미지 선택').setInputFiles(pcbFixture)
  await page.getByLabel('제품', { exact: true }).selectOption(metadata.code)
  await page.getByLabel('공정', { exact: true }).selectOption(metadata.code)
  await page.getByLabel(/검사 일시/).fill('2026-01-15T10:30')
  const submit = page.getByRole('button', { name: '검사 제출', exact: true })
  await submit.click()
  await expect(page.getByText('다른 검사 작업이 처리 중입니다. 잠시 뒤 다시 시도하세요.')).toBeVisible()
  await expect(page.getByText('429 · busy')).toBeHidden()
  await expect(submit).toBeDisabled()
  expect(keys).toHaveLength(1)
  await page.clock.fastForward(8000)
  await expect(submit).toBeEnabled()
  expect(keys).toHaveLength(1)
  await submit.click()
  await expect.poll(() => keys.length).toBe(2)
  expect(keys[0]).toMatch(/^[0-9a-f-]{36}$/)
  expect(keys[1]).toBe(keys[0])
})

test('loading, network failures and scoped empty states', async ({ page }) => {
  await fixture(page)
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route('**/api/v1/dashboard', async (route) => {
    await gate
    return route.fulfill({
      status: 500,
      json: {
        request_id: 'synthetic-failure',
        error: { code: 'internal_error', message: 'The request could not be completed.' },
      },
    })
  })
  await page.route('**/api/v1/system', (route) => route.abort('failed'))
  await page.goto('/')
  await expect(page.locator('.kpi-grid').getByRole('status')).toHaveCount(5)
  release()
  const detail = page.getByRole('alert').filter({ hasText: '요청 ID synthetic-failure' })
  await detail.getByText('기술 상세 정보').click()
  await expect(detail.getByText('요청 ID synthetic-failure')).toBeVisible()
  await expect(page.getByText('연결 실패')).toBeVisible()
  await expect(page.getByText('연결됨')).toHaveCount(0)
})

test('inspection history sends filters and server cursors independently', async ({ page }) => {
  await fixture(page)
  const seen: URLSearchParams[] = []
  await page.route(/\/api\/v1\/inspections\?/, (route) => {
    const { searchParams } = new URL(route.request().url())
    seen.push(searchParams)
    const filtered = searchParams.has('judgment')
    const advanced = searchParams.has('cursor')
    return route.fulfill({
      json: {
        items: filtered || advanced ? [] : [summaryRow],
        next_cursor: filtered || advanced ? null : 'synthetic-cursor',
      },
    })
  })
  await page.goto('/results')
  await page.getByRole('button', { name: '다음' }).click()
  await expect(page.getByText('조회 조건에 맞는 검사 기록이 없습니다.')).toBeVisible()
  expect(seen.at(-1)?.get('cursor')).toBe('synthetic-cursor')
  await page.getByLabel('판정', { exact: true }).selectOption('defective')
  await expect.poll(() => seen.at(-1)?.get('judgment')).toBe('defective')
  expect(seen.at(-1)?.has('cursor')).toBe(false)
})

test('live FastAPI with an isolated empty application DB', async ({
  page,
  request,
  baseURL,
}, testInfo) => {
  test.skip(!process.env.ICT_FRONTEND_LIVE, 'Set ICT_FRONTEND_LIVE for the isolated real backend.')
  const origin = await loginWorkflow(page, request, baseURL!)
  for (const endpoint of [
    '/health',
    '/ready',
    '/v1/models',
    '/api/v1/system',
    '/api/v1/dashboard',
    '/api/v1/products',
    '/api/v1/processes',
    '/api/v1/inspections',
    '/openapi.json',
  ]) {
    expect((await request.get(endpoint)).status(), endpoint).toBe(200)
  }
  expect(
    (await request.get('/api/v1/system', { headers: { Origin: 'https://untrusted.invalid' } })).status(),
  ).toBe(403)
  expect((await request.post('/api/v1/products', { data: {} })).status()).toBe(403)
  expect((await request.post('/api/v1/products', { headers: origin, data: {} })).status()).toBe(422)
  await page.setViewportSize({ width: 1440, height: 960 })
  await page.goto('/')
  await expect(page.getByText('표시할 검사 이미지가 없습니다.')).toBeVisible()
  await expect(page.getByText('조회 기간에 검사 기록이 없습니다.')).toBeVisible()
  await expect(page.getByText('연결됨')).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('live-empty-dashboard-1440.png'), fullPage: true })
})
