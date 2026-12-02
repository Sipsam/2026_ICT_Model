import { useEffect, useState } from 'react'
import { ApiError } from '../lib/api'

export function useRetryWindow(error: Error | null) {
  const [released, setReleased] = useState<Error | null>(null)
  const delay = error instanceof ApiError && error.status === 429 ? error.retryAfterMs : undefined
  useEffect(() => {
    if (!delay) return
    const timer = window.setTimeout(() => setReleased(error), delay)
    return () => window.clearTimeout(timer)
  }, [error, delay])
  return !!delay && released !== error
}
