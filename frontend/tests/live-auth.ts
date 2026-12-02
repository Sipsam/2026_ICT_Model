import { expect, type APIRequestContext, type Page } from '@playwright/test'

const app = '/api/v1'

export async function loginWorkflow(page: Page, request: APIRequestContext, baseURL: string) {
  const headers = { Origin: new URL(baseURL).origin }
  const auth = {
    username: process.env.ICT_TEST_USERNAME ?? 'fixture-admin',
    password: process.env.ICT_TEST_PASSWORD ?? 'synthetic fixture passphrase',
  }
  const csrf = async (client: APIRequestContext) =>
    (await (await client.get(`${app}/auth/csrf`)).json()).csrf_token as string
  for (const client of [page.request, request]) {
    const response = await client.post(`${app}/auth/login`, {
      headers: { ...headers, 'X-CSRF-Token': await csrf(client) },
      data: auth,
    })
    expect(response.status()).toBe(200)
  }
  return { ...headers, 'X-CSRF-Token': await csrf(request) }
}
