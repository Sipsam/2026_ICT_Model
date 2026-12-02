import { defineConfig } from '@playwright/test'

const integratedPort = process.env.ICT_FRONTEND_INTEGRATED_PORT
if (
  integratedPort !== undefined &&
  (!/^\d{1,5}$/.test(integratedPort) || Number(integratedPort) < 1 || Number(integratedPort) > 65535)
) {
  throw new Error('ICT_FRONTEND_INTEGRATED_PORT must be a TCP port.')
}
const baseURL = `http://127.0.0.1:${integratedPort ?? '5173'}`

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  workers: 1,
  use: {
    baseURL,
    channel: process.env.ICT_BROWSER_CHANNEL || undefined,
    trace: 'retain-on-failure',
  },
  webServer: integratedPort
    ? undefined
    : {
        command: 'npm run dev',
        url: 'http://127.0.0.1:5173',
        reuseExistingServer: false,
      },
})
