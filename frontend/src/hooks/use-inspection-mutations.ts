import { useMutation, useQueryClient } from '@tanstack/react-query'
import { api, responseData, type Schema } from '../lib/api'
import { refreshInspectionReads } from '../lib/query'

export function useReviewMutation(id: string) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Schema['ReviewInput']) =>
      api
        .POST('/api/v1/inspections/{id}/reviews', { params: { path: { id } }, body })
        .then(responseData),
    onSuccess: () => refreshInspectionReads(client, id),
  })
}

export function useImportCommit(id: string) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Schema['ImportCommit']) =>
      api.POST('/api/v1/imports/{id}/commit', { params: { path: { id } }, body }).then(responseData),
    onSuccess: async () => {
      await Promise.all([
        refreshInspectionReads(client),
        client.invalidateQueries({ queryKey: ['import', id] }),
      ])
    },
  })
}
