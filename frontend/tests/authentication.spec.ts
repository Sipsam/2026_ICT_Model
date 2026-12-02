import { expect as baseExpect, test, type Page } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import type { Schema } from '../src/lib/api'

test.skip(
  process.env.ICT_FRONTEND_WORKFLOW !== 'auth',
  'Requires a fresh isolated authentication fixture.',
)
const expect = baseExpect.configure({ timeout: 15_000 })
const password = 'synthetic fixture passphrase'
const generator = fileURLToPath(new URL('./live-fixture.py', import.meta.url))

async function login(page: Page, username: string, secret = password) {
  await page.goto('/login')
  await page.getByLabel('사용자 이름').fill(username)
  await page.getByLabel('비밀번호', { exact: true }).fill(secret)
  await page.getByRole('button', { name: '로그인', exact: true }).click()
  await page.waitForURL((url) => url.pathname !== '/login')
}

async function register(page: Page, username: string, displayName: string) {
  await page.goto('/register')
  await page.getByLabel('사용자 이름').fill(username)
  await page.getByLabel('표시 이름').fill(displayName)
  await page.getByLabel('비밀번호', { exact: true }).fill(password)
  await page.getByLabel('비밀번호 확인').fill(password)
  await page.getByRole('button', { name: '가입 신청' }).click()
  await expect(page.getByRole('heading', { name: '승인 대기' })).toBeVisible()
}

async function action(page: Page, label: string) {
  page.once('dialog', (dialog) => void dialog.accept())
  await page.getByRole('button', { name: label, exact: true }).click()
}

async function mutate(page: Page, url: string, data: Record<string, unknown>) {
  const origin = new URL(page.url()).origin
  const { csrf_token } = await (await page.request.get('/api/v1/auth/csrf')).json()
  return page.request.post(url, { headers: { Origin: origin, 'X-CSRF-Token': csrf_token }, data })
}

test('registration, approved operator, attributed reviewer and admin safety', async ({
  browser,
  page,
}, info) => {
  test.setTimeout(140_000)
  await page.goto('/results')
  await expect(page).toHaveURL(/\/login$/)
  await expect(page.getByRole('heading', { name: '로그인' })).toBeVisible()
  expect((await page.request.get('/api/v1/dashboard')).status()).toBe(401)
  const operator = await browser.newPage({ baseURL: new URL(page.url()).origin })
  const reviewer = await browser.newPage({ baseURL: new URL(page.url()).origin })
  await register(operator, 'browser-operator', '브라우저 운영자')
  await register(reviewer, 'browser-reviewer', '브라우저 검토자')
  await login(operator, 'browser-operator')
  await expect(operator).toHaveURL(/\/pending-approval$/)

  await login(page, 'fixture-admin')
  await expect(page.getByRole('link', { name: '사용자 관리', exact: true })).toBeVisible()
  await page.goto('/admin/users')
  await page.reload()
  for (const [name, role] of [
    ['browser-operator', 'operator'],
    ['browser-reviewer', 'reviewer'],
  ] as const) {
    const row = page.getByRole('row').filter({ hasText: name })
    await row.getByLabel(`${name} 역할`).selectOption(role)
    page.once('dialog', (dialog) => void dialog.accept())
    await row.getByRole('button', { name: '가입 승인' }).click()
    await expect(row).toHaveCount(0)
  }
  for (const [kind, code] of [
    ['products', 'PCB'],
    ['processes', 'SMT'],
  ]) {
    expect((await mutate(page, `/api/v1/${kind}`, { code, name: code })).status()).toBe(201)
  }

  await login(operator, 'browser-operator')
  await expect(operator.getByRole('link', { name: '검사 관리', exact: true })).toBeVisible()
  await expect(operator.getByRole('link', { name: '데이터 입력', exact: true })).toBeVisible()
  await expect(operator.getByRole('link', { name: '사용자 관리', exact: true })).toHaveCount(0)
  await operator.goto('/admin/users')
  await expect(operator).toHaveURL(/\/403$/)
  await operator.goto('/inspection-management')
  const fixture = info.outputPath('synthetic.png')
  execFileSync(process.env.ICT_FRONTEND_PYTHON ?? 'python', [generator, 'image', fixture])
  await operator.locator('input[type=file]').setInputFiles(fixture)
  await operator.getByLabel('제품', { exact: true }).selectOption('PCB')
  await operator.getByLabel('공정', { exact: true }).selectOption('SMT')
  const now = new Date()
  now.setMinutes(now.getMinutes() - now.getTimezoneOffset())
  await operator.getByLabel(/검사 일시/).fill(now.toISOString().slice(0, 16))
  await operator.getByRole('button', { name: '검사 제출', exact: true }).click()
  await expect(operator.getByText(/처리 완료 · 처리/)).toBeVisible()
  await operator.getByRole('link', { name: '검사 상세', exact: true }).click()
  await expect(operator.getByRole('heading', { name: '검토 변경 이력' })).toBeVisible()
  await expect(operator.getByRole('button', { name: '검토 저장' })).toHaveCount(0)
  const path = new URL(operator.url()).pathname
  const api = path.replace('/results/', '/api/v1/inspections/')
  const before = (await (await operator.request.get(api)).json()) as Schema['InspectionDetail']
  const who = (await (await operator.request.get('/api/v1/auth/me')).json()) as Schema['SignedIn']
  expect(before.created_by).toBe(who.id)
  expect(
    (
      await mutate(operator, api + '/reviews', { expected_revision: 0, final_judgment: 'normal' })
    ).status(),
  ).toBe(403)
  await operator.getByRole('button', { name: '로그아웃', exact: true }).click()
  await expect(operator).toHaveURL(/\/login$/)
  expect((await operator.request.get(api + '/image')).status()).toBe(401)

  await login(reviewer, 'browser-reviewer')
  await expect(reviewer.getByRole('link', { name: '검사 관리', exact: true })).toBeVisible()
  await reviewer.goto(path)
  await reviewer.getByLabel('최종 판정', { exact: true }).selectOption('normal')
  await reviewer.getByLabel('검토 메모').fill('격리된 브라우저 검증')
  await reviewer.getByLabel('최종 판정을 새 검토 이력으로 저장합니다.').check()
  await reviewer.getByRole('button', { name: '검토 저장' }).click()
  await expect(reviewer.getByText('검토 리비전 1 저장')).toBeVisible()
  const after = (await (await reviewer.request.get(api)).json()) as Schema['InspectionDetail']
  expect(after.ai_evidence).toEqual(before.ai_evidence)
  expect(after.latest_review?.reviewer_id).toBe('브라우저 검토자')
  expect(after.latest_review?.reviewer_user_id).toBeTruthy()

  await page.goto('/admin/audit-logs')
  await page.reload()
  await expect(page.getByRole('cell', { name: '최종판정 등록' })).toBeVisible()
  await page.goto('/admin/users')
  await page.getByLabel('계정 상태').selectOption('active')
  await page.getByRole('button', { name: '검색', exact: true }).click()
  const target = page.getByRole('row').filter({ hasText: 'browser-reviewer' })
  await target.getByLabel('browser-reviewer 역할').selectOption('viewer')
  page.once('dialog', (dialog) => void dialog.accept())
  await target.getByRole('button', { name: '역할 변경', exact: true }).click()
  await expect(target.getByRole('cell', { name: '조회 전용', exact: true })).toBeVisible()
  expect((await reviewer.request.get(api)).status()).toBe(401)
  await login(reviewer, 'browser-reviewer')
  await expect(reviewer.getByRole('link', { name: '검사 관리', exact: true })).toHaveCount(0)
  await reviewer.goto('/profile')
  await reviewer.reload()
  await expect(reviewer.getByRole('heading', { name: '내 계정' })).toBeVisible()
  await reviewer.getByLabel('현재 비밀번호', { exact: true }).fill(password)
  await reviewer.getByLabel('새 비밀번호', { exact: true }).fill('changed synthetic browser credential')
  await reviewer
    .getByLabel('새 비밀번호 확인', { exact: true })
    .fill('changed synthetic browser credential')
  await reviewer.getByRole('button', { name: '비밀번호 변경', exact: true }).click()
  await expect(reviewer).toHaveURL(/\/login$/)
  await login(reviewer, 'browser-reviewer', 'changed synthetic browser credential')
  await expect(reviewer.getByRole('link', { name: '내 계정', exact: true })).toBeVisible()
  page.once('dialog', (dialog) => void dialog.accept())
  await target.getByRole('button', { name: '계정 비활성화', exact: true }).click()
  await expect(target).toHaveCount(0)
  await reviewer.goto('/profile')
  await expect(reviewer).toHaveURL(/\/login$/)

  const admin = page.getByRole('row').filter({ hasText: 'fixture-admin' })
  await page.getByLabel('사용자 이름 또는 표시 이름').fill('fixture-admin')
  await page.getByRole('button', { name: '검색', exact: true }).click()
  await action(page, '계정 비활성화')
  await expect(admin.getByRole('alert')).toHaveText(/마지막 활성 관리자/)
  await page.goto('/admin/audit-logs')
  await expect(page.getByRole('cell', { name: '계정 비활성화' })).toBeVisible()
  await operator.close()
  await reviewer.close()
})
