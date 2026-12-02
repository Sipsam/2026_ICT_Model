import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import openapiTS, { astToString } from 'openapi-typescript'

const temp = mkdtempSync(join(tmpdir(), 'ict-openapi-'))
try {
  const file = join(temp, 'schema.json')
  execFileSync(process.env.ICT_FRONTEND_PYTHON || 'python', ['scripts/export_openapi.py', file], {
    stdio: 'inherit',
  })
  const { openapi, errors } = JSON.parse(readFileSync(file, 'utf8'))
  for (const path of Object.keys(openapi.paths)) {
    if (path.startsWith('/v1/predictions')) delete openapi.paths[path]
  }
  const schemas = {}
  const responses = {}
  function include(node) {
    if (!node || typeof node !== 'object') return node
    if (Array.isArray(node)) return node.map(include)
    if (node.$ref?.startsWith('#/components/schemas/')) {
      const key = node.$ref.split('/').at(-1)
      if (!(key in schemas)) {
        schemas[key] = null
        schemas[key] = include(openapi.components.schemas[key])
      }
      return { $ref: '#/$defs/' + key }
    }
    return Object.fromEntries(Object.entries(node).map(([key, value]) => [key, include(value)]))
  }
  for (const [path, methods] of Object.entries(openapi.paths)) {
    for (const [method, operation] of Object.entries(methods)) {
      for (const [status, response] of Object.entries(operation.responses)) {
        if (!status.startsWith('2') && !(path === '/ready' && status === '503')) continue
        const content = Object.entries(response.content ?? {}).map(([mime, entry]) => [
          mime.split(';')[0],
          mime === 'application/json' ? include(entry.schema) : true,
        ])
        if (status === '204' && !content.length) content.push(['', true])
        if (content.length)
          responses[`${method.toUpperCase()} ${path} ${status}`] = Object.fromEntries(content)
      }
    }
  }

  const output = {
    'src/types/openapi.d.ts': astToString(
      await openapiTS(openapi, {
        alphabetize: true,
        defaultNonNullable: false,
      }),
    ),
    'src/types/api-contract.json': JSON.stringify({ schemas, responses, errors }, null, 2) + '\n',
  }
  for (const [name, content] of Object.entries(output)) {
    if (process.argv.includes('--check')) {
      if (readFileSync(name, 'utf8').replaceAll('\r\n', '\n') !== content) {
        throw new Error(`API drift in ${name}. Run npm run api:generate.`)
      }
    } else {
      writeFileSync(name, content)
    }
  }
} finally {
  rmSync(temp, { recursive: true })
}
