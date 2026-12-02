import type { ComponentProps } from 'react'
import { Slot } from '@radix-ui/react-slot'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

// Project-local shadcn/ui source pattern with ICT control tokens.
export function Button({
  asChild,
  primary,
  className,
  ...props
}: ComponentProps<'button'> & { asChild?: boolean; primary?: boolean }) {
  const Component = asChild ? Slot : 'button'
  return (
    <Component
      {...(!asChild && { type: 'button' })}
      {...props}
      className={twMerge(clsx('control button', primary && 'button-primary', className))}
    />
  )
}

export function Input({ className, ...props }: ComponentProps<'input'>) {
  return <input {...props} className={twMerge(clsx('control', className))} />
}

export function Card({ className, ...props }: ComponentProps<'section'>) {
  return <section {...props} className={twMerge(clsx('card', className))} />
}

export function Badge({ className, ...props }: ComponentProps<'span'>) {
  return <span {...props} className={twMerge(clsx('badge', className))} />
}

export function Skeleton({ className, ...props }: ComponentProps<'div'>) {
  return <div {...props} aria-hidden="true" className={twMerge(clsx('skeleton', className))} />
}
