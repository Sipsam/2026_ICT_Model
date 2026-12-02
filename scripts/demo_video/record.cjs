const assert = require('node:assert/strict')
const { createHash } = require('node:crypto')
const fs = require('node:fs/promises')
const path = require('node:path')
const { chromium } = require(process.env.ICT_PLAYWRIGHT || 'playwright')

const PIN = '88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613'
const PUBLIC = 'https://ict-bisang.kro.kr'
const API = '/api/v1'
const viewport = { width: 1920, height: 1080 }
const [rootArg, sessionArg, sampleArg, stages = 'accounts,inspection,review,imports,reporting,public'] = process.argv.slice(2)
const root = path.resolve(rootArg)
const session = path.resolve(sessionArg)
const sample = path.resolve(sampleArg)
const recordings = path.join(root, 'raw-recordings')
const originals = path.join(root, 'screenshots/originals')
const verification = path.join(root, 'verification')
const receipts = path.join(session, 'demo-state.json')
const hash = (buffer) => createHash('sha256').update(buffer).digest('hex')
const write = (file, value) => fs.writeFile(file, JSON.stringify(value, null, 2) + '\n')
let browser, origin, accounts, state, page, start, segments
let activeSegment
const heading = (name) => page.getByRole('heading', { name, exact: true })
const button = (name) => page.getByRole('button', { name, exact: true })
const label = (name) => page.getByLabel(name, { exact: typeof name === 'string' })
const link = (name) => page.getByRole('link', { name, exact: true })
const hold = (ms = 1300) => page.waitForTimeout(ms)
const wait = (locator) => locator.waitFor({ state: 'visible' })
const elapsed = () => (performance.now() - start) / 1000
const screenshot = async (file) => {
  await page.evaluate(() => document.fonts.ready)
  await page.screenshot({ path: path.join(originals, file + '.png'), animations: 'disabled' })
}
const nav = async (name) => {
  await page.getByRole('navigation', { name: '주 메뉴' }).getByRole('link', { name, exact: true }).click()
  await wait(page.getByRole('heading', { level: 1 }))
}
const focus = async (locator) => {
  await wait(locator)
  await locator.evaluate((element) => element.scrollIntoView({ block: 'center', behavior: 'smooth' }))
  await hold(600)
}
async function scene(name, workflow) {
  console.log(name)
  activeSegment = name
  const from = elapsed()
  await workflow()
  await hold(2000)
  segments[name] = { from, to: elapsed() }
}
async function read(url) {
  const response = await page.request.get(url)
  assert.equal(response.status(), 200, url.split('?')[0])
  return response.json()
}
async function post(url, status, options) {
  const { csrf_token } = await read(API + '/auth/csrf')
  const response = await page.request.post(API + url, {
    ...options, headers: { Origin: origin, 'X-CSRF-Token': csrf_token, ...options.headers },
  })
  assert.equal(response.status(), status, url)
  return response.json()
}
async function goto(url) {
  const response = await page.goto(url)
  assert(response?.ok())
}
async function login(role, show = false) {
  await goto('/login')
  await wait(heading('로그인'))
  if (show) {
    await screenshot('01-login')
    await hold(2300)
  }
  await label('사용자 이름').fill(accounts[role].username)
  await label('비밀번호').fill(accounts[role].password)
  await button('로그인').click()
  await page.waitForURL((url) => url.pathname === '/')
  const user = await read(API + '/auth/me')
  assert.equal(user.role, role)
  assert.equal(user.username, accounts[role].username)
  return user
}
async function logout() {
  await button('로그아웃').click()
  await page.waitForURL('**/login')
  assert.equal((await page.request.get(API + '/auth/me')).status(), 401)
}
async function signUp(role, show = false) {
  const account = accounts[role]
  await goto('/register')
  await wait(heading('회원가입'))
  if (show) {
    await screenshot('02-registration')
    await hold(2500)
  }
  await label('사용자 이름').fill(account.username)
  await label('표시 이름').fill(account.displayName)
  await label('비밀번호').fill(account.password)
  await label('비밀번호 확인').fill(account.password)
  await button('가입 신청').click()
  await wait(heading('승인 대기'))
}
async function seedCsv() {
  for (const [type, code, name] of [
    ['products', 'DEMO-PCB', 'PCB 제어보드 · 합성 시연'],
    ['products', 'DEMO-AOI', 'PCB 표면실장 보드 · 시연'],
    ['processes', 'DEMO-SMT', 'SMT 외관검사'],
    ['processes', 'DEMO-OPT', '광학 재검사'],
  ]) {
    await post('/' + type, 201, { data: { code, name } })
  }
  const file = await fs.readFile(path.join(session, 'fixtures/synthetic-inspections.csv'))
  const job = await post('/imports', 201, {
    headers: { 'Idempotency-Key': 'step24-seed-csv' },
    multipart: { file: { name: 'synthetic-inspections.csv', mimeType: 'text/csv', buffer: file } },
  })
  const url = '/imports/' + job.id
  const types = ['cold_solder', 'misalignment', 'short', 'missing', 'tombstone']
  const preview = await post(url + '/preview', 200, {
    data: {
      sheet: job.sheets[0].name,
      columns: { product_code: 0, inspected_at: 1, process_code: 2, judgment: 3, defect_type: 4, source_id: 5 },
      judgment_values: { normal: 'normal', defective: 'defective' },
      defect_values: Object.fromEntries(types.map((type) => [type, type])),
      source_namespace: 'step23-synthetic-csv', timezone: 'Asia/Seoul',
    },
  })
  assert(preview.plan_id)
  await post(url + '/commit', 200, { data: { plan_id: preview.plan_id, duplicate_policy: 'skip_identical' } })
  assert.equal((await read(API + '/dashboard')).summary.total, 10)
}
async function accountsStage() {
  await scene('registration', () => signUp('operator', true))
  await signUp('reviewer')
  await signUp('viewer')
  await login('admin')
  await seedCsv()
  await goto('/admin/users')
  await scene('approval', async () => {
    for (const role of ['operator', 'reviewer', 'viewer']) {
      const { username } = accounts[role]
      const row = page.getByRole('row').filter({ hasText: username })
      await row.getByLabel(username + ' 역할').selectOption(role)
      await hold(600)
      page.once('dialog', (dialog) => void dialog.accept())
      await row.getByRole('button', { name: '가입 승인' }).click()
      await row.waitFor({ state: 'hidden' })
    }
  })
  await logout()
  await scene('login-dashboard', async () => {
    const user = await login('operator', true)
    state.operator = user.id
    await wait(page.locator('.kpi').first())
    assert.equal((await read(API + '/dashboard')).summary.total, 10)
    await hold(1200)
    await screenshot('03-dashboard')
  })
}
async function inspectionStage() {
  const user = await login('operator')
  const model = await read('/v1/models')
  assert.equal(model.bundle_id, PIN)
  assert.equal(model.research_only, true)
  assert.equal(model.deployment_eligible, false)
  assert.equal(model.redistribution_verified, false)
  assert.equal((await read('/ready')).status, 'ready')
  await nav('검사 관리')
  await scene('upload', async () => {
    await label('검사 이미지 선택').setInputFiles(sample)
    await hold(700)
    await label('제품').selectOption('DEMO-AOI')
    await label('공정').selectOption('DEMO-OPT')
    const local = await page.evaluate(() => {
      const now = new Date()
      return new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
    })
    await label(/검사 일시/).fill(local)
    await screenshot('04-inspection-upload')
  })
  await scene('inference', async () => {
    const accepted = page.waitForResponse((res) => res.url().endsWith('/inspection-submissions') && res.request().method() === 'POST')
    const begin = performance.now()
    await button('검사 제출').click()
    const response = await accepted
    assert.equal(response.status(), 202)
    const initial = await response.json()
    assert.equal(initial.state, 'running')
    await wait(page.getByText(/처리 중 · 처리/))
    const status = page.getByText(/처리 중 · 처리/).first()
    await status.evaluate((element) => element.scrollIntoView({ block: 'center' }))
    await screenshot('05-inspection-processing')
    await page.getByText(/처리 완료 · 처리/).waitFor({ timeout: 150000 })
    state.wallSeconds = (performance.now() - begin) / 1000
    const result = await read(response.headers().location)
    assert.equal(result.state, 'completed')
    assert.equal(result.items.length, 1)
    state.id = result.items[0].inspection_id
    assert(state.id)
  })
  const inspection = API + '/inspections/' + state.id
  const before = await read(inspection)
  assert.equal(before.created_by, user.id)
  assert.equal(before.ai_evidence.execution, 'complete')
  assert.equal(before.ai_evidence.bundle_id, PIN)
  const original = await page.request.get(inspection + '/image')
  assert(original.ok())
  const imageHash = hash(await fs.readFile(sample))
  assert.equal(hash(await original.body()), imageHash)
  state.aiEvidenceHash = hash(JSON.stringify(before.ai_evidence))
  await write(receipts, state)
  await write(path.join(verification, 'inference.json'), {
    bundleId: PIN, modelFlags: { researchOnly: true, deploymentEligible: false, redistributionVerified: false },
    image: path.basename(sample), imageSha256: imageHash,
    aiJudgment: before.ai_judgment, aiDefectTypes: before.ai_defect_types,
    executionStatus: before.execution_status, inferenceMs: before.inference_elapsed_ms,
    submitToVisibleCompletionSeconds: state.wallSeconds,
    roiCount: before.ai_evidence.objects.length, originalBytesMatch: true, submittedByOperator: true,
    decisionCodes: before.inference_reason_codes,
  })
  await scene('result', async () => {
    await link('검사 상세').click()
    await wait(heading('검사 상세'))
    await wait(page.locator('.roi-frame img'))
    await hold(600)
    await screenshot('06-inspection-result')
  })
  assert(before.ai_evidence.objects.length > 0, 'Public PCB sample produced no ROI')
  await scene('roi', async () => {
    await button('영역 1').click()
    await wait(heading('영역 1 판정 근거'))
    await wait(page.locator('.roi-frame svg .roi-box').first())
    await focus(heading('원본 이미지 및 검사 영역'))
    await screenshot('07-roi-evidence')
    await hold(2400)
    await focus(heading('영역 1 판정 근거'))
    await screenshot('07b-roi-scores')
  })
}
async function reviewStage() {
  const user = await login('reviewer')
  assert.notEqual(user.id, state.operator)
  const inspection = API + '/inspections/' + state.id
  await goto('/results/' + state.id)
  assert.equal((await read(inspection)).review_revision, 0)
  await scene('review', async () => {
    await focus(label('최종 판정'))
    await label('최종 판정').selectOption('defective')
    await label('최종 불량 유형').selectOption('misalignment')
    await label(/^검토 메모/).fill('공개 시연 표본의 장착 위치를 확인하여 불량으로 기록합니다.')
    await label('최종 판정을 새 검토 이력으로 저장합니다.').check()
    await screenshot('08-human-review')
    await hold(2000)
    await button('검토 저장').click()
    await wait(page.getByText('검토 리비전 1 저장'))
  })
  await scene('review-history', async () => {
    await focus(heading('검토 변경 이력'))
    await screenshot('09-review-history')
  })
  const after = await read(inspection)
  assert.equal(hash(JSON.stringify(after.ai_evidence)), state.aiEvidenceHash)
  assert.equal(after.human_final_judgment, 'defective')
  assert.equal(after.latest_review.reviewer_user_id, user.id)
  assert.equal((await read(inspection + '/reviews')).items.length, 1)
  await write(path.join(verification, 'review.json'), {
    aiEvidenceUnchanged: true, separateOperatorAndReviewer: true, reviewerAttributed: true,
    revision: after.review_revision, humanFinalJudgment: after.human_final_judgment,
  })
}
async function mapXlsx() {
  await goto('/data-import')
  await label('검사 데이터 파일').setInputFiles(path.join(session, 'fixtures/synthetic-inspections.xlsx'))
  await hold(400)
  await button('파일 업로드').click()
  await label('시트').selectOption('Inspection')
  await label('출처 이름 (중복 확인 기준)').fill('step23-synthetic-xlsx')
  for (const [index, name] of ['제품 코드', '검사 일시', '검사 공정', '판정', '불량 유형', '출처 식별자'].entries()) {
    await label(name + (index === 5 ? ' (선택)' : ' (필수)')).selectOption(String(index))
    await hold(180)
  }
  await button('표본의 판정 값 추가').click()
  const fields = page.getByLabel(/판정 원본 값 \d/)
  for (let index = 0; index < await fields.count(); index++) {
    const value = await fields.nth(index).inputValue()
    if (value === 'OK' || value === 'NG') {
      await label('판정 표준 값 ' + (index + 1)).selectOption(value === 'OK' ? 'normal' : 'defective')
    }
  }
  await button('표본의 불량 유형 값 추가').click()
  const defectFields = page.getByLabel(/불량 유형 원본 값 \d/)
  const known = ['cold_solder', 'misalignment', 'short', 'missing', 'tombstone']
  for (let index = 0; index < await defectFields.count(); index++) {
    const value = await defectFields.nth(index).inputValue()
    assert(known.includes(value), 'Unexpected synthetic defect type')
    await label('불량 유형 표준 값 ' + (index + 1)).selectOption(value)
  }
}
async function importsStage() {
  await login('operator')
  await scene('mapping', async () => {
    await mapXlsx()
    await focus(label('판정 (필수)'))
    await screenshot('10-data-import-mapping')
    await hold(2500)
    await focus(label('판정 표준 값 1'))
    await screenshot('10b-data-import-value-mapping')
  })
  await scene('preview', async () => {
    const previewResponse = page.waitForResponse((response) => response.url().endsWith('/preview') && response.request().method() === 'POST', { timeout: 12000 })
    await button('매핑 검증').click()
    const response = await previewResponse
    const result = await response.json()
    assert.equal(response.status(), 200, JSON.stringify(result.error?.code))
    assert.equal(result.valid_count, 10, JSON.stringify(result.errors?.map(({ code, field }) => ({ code, field }))))
    const status = page.getByRole('status').filter({ hasText: '확정 가능 10행' })
    await focus(status)
    await screenshot('11-data-import-preview')
  })
  await scene('import-commit', async () => {
    await label(/검증된 계획의 신규 행을 저장/).check()
    await hold(650)
    await button('가져오기 확정').click()
    const saved = page.getByRole('status').filter({ hasText: '저장 10건' })
    await focus(saved)
    await screenshot('12-data-import-completed')
  })
  await scene('duplicate', async () => {
    await mapXlsx()
    await button('매핑 검증').click()
    const duplicate = page.getByText(/동일 중복 10행/).first()
    await focus(duplicate)
    await screenshot('12b-data-import-duplicates')
  })
  const entries = await read(API + '/inspections?source_kind=spreadsheet')
  assert.equal(entries.items.length, 20)
  await write(path.join(verification, 'imports.json'), { syntheticCsv: 10, syntheticXlsx: 10, duplicatePreview: 10 })
}
async function reportingStage() {
  await login('reviewer')
  await scene('analytics', async () => {
    await nav('통계 분석')
    await label('제품').selectOption('DEMO-PCB')
    const csv = await fs.readFile(path.join(session, 'fixtures/synthetic-inspections.csv'), 'utf8')
    const date = csv.split(/\r?\n/)[1].split(',')[1].slice(0, 10)
    await label('시작 일시 (현지 시각)').fill(date + 'T00:00')
    await button('필터 적용').click()
    await wait(page.getByText(/검사 20건 · 검토 적체/))
    await hold(700)
    await screenshot('13-analytics')
    await hold(1200)
    await focus(heading('불량 유형별 빈도'))
    await screenshot('13b-analytics-distribution')
  })
  await scene('export', async () => {
    await nav('데이터 관리')
    await label('제품').selectOption('DEMO-PCB')
    await label('데이터 출처').selectOption('spreadsheet')
    await button('필터 적용').click()
    await page.getByRole('cell', { name: '외부 가져오기', exact: true }).first().waitFor()
    await screenshot('14-data-management')
    const waiting = page.waitForEvent('download')
    await button('XLSX 다운로드').click()
    const download = await waiting
    assert.equal(download.suggestedFilename(), 'inspections.xlsx')
    await download.saveAs(path.join(verification, 'filtered-synthetic-export.xlsx'))
    await screenshot('15-export')
  })
  await logout()
  await login('admin')
  await scene('users', async () => {
    await link('사용자 관리').click()
    await label('계정 상태').selectOption('active')
    await button('검색').click()
    for (const role of Object.keys(accounts)) {
      await wait(page.getByRole('row').filter({ hasText: accounts[role].username }))
    }
    await screenshot('17-user-management')
  })
  await scene('audit', async () => {
    await link('감사 로그').click()
    for (const [action, text, file] of [
      ['submit', '검사 제출', '18-audit-log'],
      ['review', '최종판정 등록', '18b-audit-log-review'],
    ]) {
      await label('이벤트 유형').selectOption(action)
      await button('검색').click()
      await wait(page.getByRole('cell', { name: text, exact: true }))
      const entries = await read(API + '/admin/audit-logs?action=' + action)
      const actor = action === 'submit' ? 'operator' : 'reviewer'
      assert(entries.items.some((entry) => entry.action === action && entry.actor_role === actor))
      await screenshot(file)
      await hold(1800)
    }
  })
  await scene('models', async () => {
    await nav('모델 관리')
    await wait(page.getByText('모델 준비됨', { exact: true }))
    await wait(page.getByText(PIN, { exact: true }))
    await screenshot('16-model-management')
  })
}
async function publicStage() {
  await scene('public-https', async () => {
    await goto(PUBLIC + '/')
    await wait(heading('로그인'))
    assert.equal(new URL(page.url()).origin, PUBLIC)
    assert.equal((await page.request.get(PUBLIC + API + '/inspections')).status(), 401)
    const response = await page.request.get(PUBLIC + '/ready')
    assert.equal(response.status(), 200)
    await screenshot('19-public-https')
    await write(path.join(verification, 'public-https.json'), {
      origin: PUBLIC, anonymousProtectedApiStatus: 401, readinessHttpStatus: 200,
      productionLogin: false, productionWrites: false,
    })
  })
}
async function recordStage(name, workflow) {
  const isPublic = name === 'public'
  const temporary = path.join(recordings, 'incoming')
  const context = await browser.newContext({
    baseURL: isPublic ? PUBLIC : origin, viewport, deviceScaleFactor: 1, locale: 'ko-KR',
    timezoneId: 'Asia/Seoul', recordVideo: { dir: temporary, size: viewport },
  })
  await context.route('**/*', (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const permitted = url.origin === (isPublic ? PUBLIC : origin) &&
      (!isPublic || ['GET', 'HEAD'].includes(request.method()))
    return permitted ? route.continue() : route.abort()
  })
  start = performance.now()
  page = await context.newPage()
  page.setDefaultTimeout(22000)
  segments = {}
  let complete = false
  try {
    await workflow()
    complete = true
  } finally {
    const captureEnd = elapsed()
    const recording = page.video()
    await context.close()
    const file = name + (complete ? '.webm' : '-partial.webm')
    await recording.saveAs(path.join(recordings, file))
    await recording.delete()
    for (const segment of Object.values(segments)) Object.assign(segment, { file, captureEnd })
    await write(path.join(recordings, 'segments-' + name + '.json'), segments)
    await write(receipts, state)
  }
}
async function main() {
  await Promise.all([recordings, originals, verification].map((dir) => fs.mkdir(dir, { recursive: true })))
  ;({ origin, accounts } = JSON.parse(await fs.readFile(path.join(session, 'local-credentials.json'), 'utf8')))
  assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(origin), 'Demo mutations require a loopback origin')
  state = await fs.readFile(receipts, 'utf8').then(JSON.parse, (error) => {
    if (error.code === 'ENOENT') return {}
    throw error
  })
  browser = await chromium.launch({ channel: 'msedge', headless: true })
  console.log('Edge', browser.version())
  try {
    const workflows = { accounts: accountsStage, inspection: inspectionStage, review: reviewStage,
      imports: importsStage, reporting: reportingStage, public: publicStage }
    for (const name of stages.split(',')) {
      assert(Object.hasOwn(workflows, name), 'Unknown recording stage')
      await recordStage(name, workflows[name])
    }
  } finally {
    await browser.close()
  }
}
main().catch((error) => {
  let message = error.message
  for (const account of Object.values(accounts ?? {})) {
    message = message.replaceAll(account.password, '[masked]')
  }
  console.error('Failed stage:', activeSegment ?? 'setup', message)
  process.exitCode = 1
})
