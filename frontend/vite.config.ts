import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

const devOrigin = 'http://127.0.0.1:5173'
const port = Number(process.env.ICT_FRONTEND_BACKEND_PORT ?? '8000')
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('ICT_FRONTEND_BACKEND_PORT must be a TCP port.')
}
const target = `http://127.0.0.1:${port}`

export default defineConfig({
  base: '/',
  plugins: [
    react(),
    tailwind(),
    {
      name: 'ict-proxy-origin',
      configureServer(server) {
        server.middlewares.use((request, response, next) => {
          if (!/^\/(?:api|v1|health|ready|openapi\.json)(?:[/?]|$)/.test(request.url ?? '')) {
            return next()
          }
          const origin = request.headers.origin
          if (
            request.headers.host !== '127.0.0.1:5173' ||
            (origin !== undefined && origin !== devOrigin) ||
            (origin === undefined && !['GET', 'HEAD'].includes(request.method ?? ''))
          ) {
            response.writeHead(403, { 'Content-Type': 'application/json' })
            return response.end(
              JSON.stringify({
                error: {
                  code: 'local_access_required',
                  message: 'Use a loopback connection and a loopback Host header.',
                },
              }),
            )
          }
          // Only a validated browser origin is translated to the upstream Host origin.
          if (origin) request.headers.origin = target
          next()
        })
      },
    },
  ],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    cors: false,
    proxy: { '^/(?:api|v1|health|ready|openapi\\.json)(?:[/?]|$)': { target, changeOrigin: true } },
  },
  build: { manifest: true },
})
