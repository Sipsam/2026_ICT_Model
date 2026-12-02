import { QueryClient, queryOptions } from '@tanstack/react-query'
import { api, ApiError, responseData, type Filters, type InspectionFilters } from './api'

export function queryRetry(count: number, error: Error) {
  return (
    count < 2 &&
    error instanceof ApiError &&
    (error.code === 'network_failure' || error.status === 429 || error.status === 503)
  )
}
export function queryDelay(count: number, error: Error) {
  return error instanceof ApiError && error.retryAfterMs !== undefined
    ? error.retryAfterMs
    : Math.min(1000 * 2 ** count, 8000)
}
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: { staleTime: 30_000, retry: queryRetry, retryDelay: queryDelay },
    mutations: { retry: false },
  },
})
export const keys = {
  system: ['system'] as const,
  models: ['models'] as const,
  catalog: (kind: 'products' | 'processes', active?: boolean) =>
    active === undefined ? (['catalog', kind] as const) : (['catalog', kind, active] as const),
  dashboard: (filters: Filters) => ['dashboard', filters ?? {}] as const,
  inspections: (filters: InspectionFilters) => ['inspections', filters] as const,
  detail: (id: string) => ['inspection', id] as const,
  reviews: (id: string) => ['reviews', id] as const,
  stats: (view: 'defect-types' | 'analytics', filters: Filters) => [view, filters ?? {}] as const,
  submission: (id: string) => ['submission', id] as const,
}

export const systemQuery = queryOptions({
  queryKey: keys.system,
  queryFn: ({ signal }) => api.GET('/api/v1/system', { signal }).then(responseData),
  staleTime: 60_000,
  refetchInterval: 25_000,
  retry: false,
})

export const dashboardQuery = (filters: Filters) =>
  queryOptions({
    queryKey: keys.dashboard(filters),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/dashboard', { params: { query: filters }, signal }).then(responseData),
  })

export const inspectionQuery = (id: string) =>
  queryOptions({
    queryKey: keys.detail(id),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/inspections/{id}', { params: { path: { id } }, signal }).then(responseData),
  })

export const inspectionPageQuery = (filters: InspectionFilters) =>
  queryOptions({
    queryKey: keys.inspections(filters),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/inspections', { params: { query: filters }, signal }).then(responseData),
  })

export function catalogQuery(kind: 'products' | 'processes', activeOnly = true) {
  return queryOptions({
    queryKey: keys.catalog(kind, activeOnly),
    queryFn: async ({ signal }) => {
      const path = kind === 'products' ? '/api/v1/products' : '/api/v1/processes'
      const items = []
      let cursor: string | undefined
      do {
        const page = responseData(
          await api.GET(path, {
            params: { query: { active: activeOnly ? true : undefined, cursor, limit: 100 } },
            signal,
          }),
        )
        items.push(...page.items)
        cursor = page.next_cursor ?? undefined
      } while (cursor)
      return items
    },
  })
}

export async function refreshInspectionReads(client: QueryClient, id?: string) {
  const roots = [['inspections'], ['dashboard'], ['analytics'], ['defect-types']]
  if (id) roots.push([...keys.detail(id)], [...keys.reviews(id)])
  await Promise.all(roots.map((queryKey) => client.invalidateQueries({ queryKey })))
}
