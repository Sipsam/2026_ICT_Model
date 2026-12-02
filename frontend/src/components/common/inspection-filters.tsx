import type { FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import type { InspectionFilters } from '../../lib/api'
import { catalogQuery } from '../../lib/query'
import { Button } from '../ui/primitives'
import { SelectField, TextField } from './fields'
import { defects, ErrorState, execution, judgments, reviewStatuses } from './presentation'

const selections = {
  judgment: Object.fromEntries(Object.entries(judgments).map(([key, item]) => [key, item.label])),
  review_status: reviewStatuses,
  defect_type: {
    ...defects,
    unknown_anomaly: '유형 미확정 이상 신호',
    unspecified: '대표 유형 미지정 불량',
  },
  execution_status: execution,
  source_kind: { direct_image: '이미지 검사', spreadsheet: '외부 가져오기' },
}

const labels = {
  judgment: '판정',
  review_status: '검토 상태',
  defect_type: '불량 유형',
  execution_status: '실행 상태',
  source_kind: '데이터 출처',
}

export function filtersFromSearch(search: URLSearchParams): InspectionFilters {
  const values: Record<string, string> = {}
  for (const key of ['from', 'to', 'product_code', 'process_code', 'bundle_id'] as const) {
    const value = search.get(key)
    if (value) values[key] = value
  }
  for (const [key, options] of Object.entries(selections)) {
    const value = search.get(key)
    if (value && Object.hasOwn(options, value)) values[key] = value
  }
  return values
}

export function filterSearch(filters: InspectionFilters) {
  return new URLSearchParams(
    Object.entries(filters).filter(
      (entry): entry is [string, string] => typeof entry[1] === 'string' && !!entry[1],
    ),
  )
}

function localDate(value?: string | null) {
  if (!value) return ''
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) return ''
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 19)
}

export function FilterForm({
  filters,
  apply,
  advanced = false,
}: {
  filters: InspectionFilters
  apply: (filters: InspectionFilters) => void
  advanced?: boolean
}) {
  const products = useQuery(catalogQuery('products', false))
  const processes = useQuery({ ...catalogQuery('processes', false), enabled: advanced })
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const params = new URLSearchParams()
    for (const [key, input] of new FormData(event.currentTarget)) {
      const value = String(input).trim()
      if (!value) continue
      if (key === 'from' || key === 'to') {
        const original = filters[key]
        params.set(
          key,
          original && value === localDate(original) ? original : new Date(value).toISOString(),
        )
      } else {
        params.set(key, value)
      }
    }
    apply(filtersFromSearch(params))
  }
  return (
    <form className="filter-form" aria-label="조회 필터" onSubmit={submit}>
      <div className="form-grid">
        <TextField
          label="시작 일시 (현지 시각)"
          name="from"
          type="datetime-local"
          step="1"
          defaultValue={localDate(filters.from)}
        />
        <TextField
          label="종료 일시 (현지 시각, 미포함)"
          name="to"
          type="datetime-local"
          step="1"
          defaultValue={localDate(filters.to)}
        />
        <SelectField label="제품" name="product_code" defaultValue={filters.product_code ?? ''}>
          <option value="">전체 제품</option>
          {filters.product_code &&
            !products.data?.some((item) => item.code === filters.product_code) && (
              <option>{filters.product_code}</option>
            )}
          {products.data?.map((item) => (
            <option key={item.id} value={item.code}>
              {item.name} ({item.code}){item.active ? '' : ' · 비활성'}
            </option>
          ))}
        </SelectField>
        {advanced && (
          <>
            <SelectField label="공정" name="process_code" defaultValue={filters.process_code ?? ''}>
              <option value="">전체 공정</option>
              {filters.process_code &&
                !processes.data?.some((item) => item.code === filters.process_code) && (
                  <option>{filters.process_code}</option>
                )}
              {processes.data?.map((item) => (
                <option key={item.id} value={item.code}>
                  {item.name} ({item.code}){item.active ? '' : ' · 비활성'}
                </option>
              ))}
            </SelectField>
            {Object.entries(selections).map(([key, options]) => (
              <SelectField
                key={key}
                label={labels[key as keyof typeof labels]}
                name={key}
                defaultValue={filters[key as keyof typeof selections] ?? ''}
              >
                <option value="">전체</option>
                {Object.entries(options).map(([value, name]) => (
                  <option key={value} value={value}>
                    {name}
                  </option>
                ))}
              </SelectField>
            ))}
            <TextField
              label="번들 ID"
              name="bundle_id"
              pattern="[0-9a-f]{64}"
              title="소문자 16진수 64자리"
              defaultValue={filters.bundle_id ?? ''}
            />
          </>
        )}
      </div>
      {[products, ...(advanced ? [processes] : [])].map(
        (query, index) =>
          query.error && (
            <ErrorState key={index} error={query.error} retry={() => void query.refetch()} />
          ),
      )}
      <div className="actions">
        <Button primary type="submit">
          필터 적용
        </Button>
        <Button
          onClick={(event) => {
            event.currentTarget.form?.reset()
            apply({})
          }}
        >
          필터 초기화
        </Button>
      </div>
    </form>
  )
}
