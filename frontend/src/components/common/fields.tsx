import { useId, type ComponentProps, type ReactNode } from 'react'
import { Input } from '../ui/primitives'

export function TextField({
  label,
  error,
  ...props
}: ComponentProps<'input'> & { label: string; error?: string }) {
  const id = useId()
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <Input
        {...props}
        id={id}
        aria-invalid={!!error}
        aria-describedby={error ? `${id}-error` : undefined}
      />
      {error && (
        <small className="field-error" id={`${id}-error`}>
          {error}
        </small>
      )}
    </div>
  )
}

export function SelectField({
  label,
  children,
  ...props
}: ComponentProps<'select'> & {
  label: string
  children: ReactNode
}) {
  const id = useId()
  return (
    <div className="field field-inline">
      <label htmlFor={id}>{label}</label>
      <select {...props} id={id} className="control">
        {children}
      </select>
    </div>
  )
}
