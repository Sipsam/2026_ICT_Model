import { zodResolver } from '@hookform/resolvers/zod'
import { useForm, type DefaultValues } from 'react-hook-form'
import { z } from 'zod'

export function useSchemaForm<
  Input extends Record<string, unknown>,
  Output extends Record<string, unknown>,
>(schema: z.ZodType<Output, Input>, defaultValues: DefaultValues<Input>) {
  return useForm<Input, unknown, Output>({ resolver: zodResolver(schema), defaultValues })
}

export const catalogCode = z
  .string()
  .trim()
  .regex(/^[A-Za-z0-9._-]{1,64}$/, '영문, 숫자, 점, 밑줄, 하이픈을 사용하세요.')
export const offsetTimestamp = z.iso
  .datetime({ offset: true })
  .regex(/T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/)

export function browserLocalTimestamp(input: string) {
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?$/.test(input)) return null
  const date = new Date(input)
  if (!Number.isFinite(date.getTime())) return null
  const local = new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString()
  return local.startsWith(input) ? date.toISOString() : null
}
