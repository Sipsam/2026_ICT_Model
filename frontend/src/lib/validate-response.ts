import Ajv2020 from 'ajv/dist/2020'
import type { ValidateFunction } from 'ajv'
import contract from '../types/api-contract.json'

const validator = new Ajv2020({ strict: false, validateFormats: false })
const compiled = new Map<string, ValidateFunction>()

export function validBody(key: string, schema: object, body: unknown) {
  let validate = compiled.get(key)
  if (!validate) {
    validate = validator.compile({ $defs: contract.schemas, ...schema })
    compiled.set(key, validate)
  }
  return validate(body)
}
