import { useMutation, useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'
import { decisionExplanations } from '../components/inspection/decision-explanations'
import type { ColumnDef } from '@tanstack/react-table'
import { usePermission } from '../lib/auth'
import { downloadInspections, inspectionImage, type InspectionFilters, type Schema } from '../lib/api'
import { inspectionPageQuery, inspectionQuery, systemQuery } from '../lib/query'
import {
  defects,
  ErrorState,
  execution,
  formatTime,
  JudgmentIndicator,
  judgments,
  LoadingState,
  PageHeader,
  reviewStatuses,
  SectionCard,
} from '../components/common/presentation'
import { OriginalImageOverlay } from '../components/inspection/original-image'
import { DataTable } from '../components/tables/data-table'
import { FilterForm, filterSearch, filtersFromSearch } from '../components/common/inspection-filters'
import { Button } from '../components/ui/primitives'
import { ReviewPanel } from './review-panel'
import { SelectField } from '../components/common/fields'

type Row = Schema['InspectionSummary']

export function historyColumns(timezone?: string, compact = false): ColumnDef<Row>[] {
  const columns: ColumnDef<Row>[] = [
    {
      id: 'inspection',
      header: '검사',
      cell: ({ row: { original } }) => (
        <Link to={`/results/${encodeURIComponent(original.id)}`}>{original.id.slice(0, 8)}</Link>
      ),
    },
    { id: 'product', header: '제품', cell: ({ row }) => row.original.product.name },
    {
      id: 'time',
      header: '검사 일시',
      cell: ({ row }) => formatTime(row.original.inspected_at, timezone),
    },
    {
      id: 'decision',
      header: '표시 판정',
      cell: ({ row }) => <JudgmentIndicator value={row.original.display_judgment} />,
    },
  ]
  if (!compact)
    columns.splice(2, 0, { id: 'process', header: '공정', cell: ({ row }) => row.original.process.name })
  if (!compact)
    columns.push(
      {
        id: 'source',
        header: '출처',
        cell: ({ row }) =>
          row.original.source_kind === 'spreadsheet' ? '외부 가져오기' : '이미지 검사',
      },
      {
        id: 'review',
        header: '검토 상태',
        cell: ({ row }) => reviewStatuses[row.original.review_status],
      },
    )
  return columns
}

export function HistoryPage({ management = false }: { management?: boolean }) {
  const canExport = usePermission('review')
  const [search, setSearch] = useSearchParams()
  const applied = filtersFromSearch(search)
  const judgment = applied.judgment
  const [paging, setPaging] = useState<{ scope: string; cursors: string[] }>({ scope: '', cursors: [] })
  const scope = search.toString()
  const cursors = paging.scope === scope ? paging.cursors : []
  const filters: InspectionFilters = { ...applied, limit: 25, cursor: cursors.at(-1) }
  const controller = useRef<AbortController>(null)
  useEffect(() => () => controller.current?.abort(), [])
  const download = useMutation({
    mutationFn: async (extension: 'csv' | 'xlsx') => {
      const request = new AbortController()
      controller.current = request
      const { blob, filename } = await downloadInspections(extension, applied, request.signal)
      request.signal.throwIfAborted()
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = filename
      anchor.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    },
  })
  const result = useQuery(inspectionPageQuery(filters))
  const system = useQuery(systemQuery)
  const next = result.data?.next_cursor

  return (
    <>
      <PageHeader title={management ? '데이터 관리' : '검사 결과'}>
        {management && canExport ? (
          <>
            <Button disabled={download.isPending} onClick={() => download.mutate('csv')}>
              CSV 다운로드
            </Button>
            <Button disabled={download.isPending} onClick={() => download.mutate('xlsx')}>
              XLSX 다운로드
            </Button>
          </>
        ) : (
          <SelectField
            label="판정"
            value={judgment ?? ''}
            onChange={(event) => {
              setPaging({ scope: '', cursors: [] })
              const updated = new URLSearchParams(search)
              if (event.target.value) updated.set('judgment', event.target.value)
              else updated.delete('judgment')
              setSearch(updated)
            }}
          >
            <option value="">전체</option>
            {Object.entries(judgments).map(([key, { label }]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </SelectField>
        )}
        {!management && (
          <Link to={{ pathname: '/data-management', search: scope }}>상세 필터 및 내보내기</Link>
        )}
        {!management && <Link to="?review_status=pending">검토 대기</Link>}
      </PageHeader>
      {management && (
        <SectionCard title="검사 이력 필터">
          <FilterForm
            key={scope}
            filters={applied}
            advanced
            apply={(next) => {
              setPaging({ scope: '', cursors: [] })
              setSearch(filterSearch(next))
            }}
          />
        </SectionCard>
      )}
      {download.isPending && <p role="status">내보내기 중</p>}
      {download.error && <ErrorState error={download.error} />}
      <SectionCard title="검사 이력">
        <DataTable
          rows={result.data?.items ?? []}
          columns={historyColumns(system.data?.timezone)}
          getRowId={(row) => row.id}
          loading={result.isPending}
          error={result.error}
          retry={() => void result.refetch()}
          label="검사 이력"
          empty="조회 조건에 맞는 검사 기록이 없습니다."
          pagination={{
            previous: cursors.length
              ? () => setPaging({ scope, cursors: cursors.slice(0, -1) })
              : undefined,
            next: next ? () => setPaging({ scope, cursors: [...cursors, next] }) : undefined,
          }}
        />
      </SectionCard>
    </>
  )
}

export function InspectionDetail() {
  const { inspectionId = '' } = useParams()
  const result = useQuery(inspectionQuery(inspectionId))
  const system = useQuery(systemQuery)
  const detail = result.data
  const reasons = decisionExplanations(detail?.inference_reason_codes ?? [])
  return (
    <>
      <PageHeader title="검사 상세">
        <Link to="/results">검사 결과</Link>
      </PageHeader>
      {result.isPending && <LoadingState />}
      {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
      {detail && (
        <div className="detail-grid">
          <SectionCard title="원본 이미지 및 검사 영역">
            <OriginalImageOverlay
              key={detail.id}
              src={detail.image ? inspectionImage(detail.id) : undefined}
              width={detail.image?.width}
              height={detail.image?.height}
              alt={`${detail.product.name} 검사 원본 이미지`}
              objects={detail.ai_evidence?.objects ?? []}
            />
          </SectionCard>
          <SectionCard title="판정 및 실행 정보">
            <dl className="definition-list">
              <div>
                <dt>검사 ID</dt>
                <dd>{detail.id}</dd>
              </div>
              <div>
                <dt>제품 · 공정</dt>
                <dd>
                  {detail.product.name} · {detail.process.name}
                </dd>
              </div>
              <div>
                <dt>검사 일시 {system.data?.timezone}</dt>
                <dd>{formatTime(detail.inspected_at, system.data?.timezone)}</dd>
              </div>
              <div>
                <dt>AI 판정</dt>
                <dd>
                  <JudgmentIndicator value={detail.ai_judgment} />
                </dd>
              </div>
              <div>
                <dt>원본 크기</dt>
                <dd>{detail.image ? `${detail.image.width} × ${detail.image.height} px` : '—'}</dd>
              </div>
              <div>
                <dt>출처</dt>
                <dd>
                  {detail.source_kind === 'spreadsheet' ? '외부 가져오기' : '이미지 검사'}
                  {detail.source_id && ` · ${detail.source_id}`}
                </dd>
              </div>
              {detail.import_origin && (
                <div>
                  <dt>가져오기 원본</dt>
                  <dd>
                    {detail.import_origin.source_namespace} · 행 {detail.import_origin.row_number}
                  </dd>
                </div>
              )}
              <div>
                <dt>사람 최종판정</dt>
                <dd>
                  <JudgmentIndicator value={detail.human_final_judgment} />
                </dd>
              </div>
              <div>
                <dt>외부 이력 판정</dt>
                <dd>
                  <JudgmentIndicator value={detail.external_judgment} />
                  {detail.external_defect_type && ` · ${defects[detail.external_defect_type]}`}
                </dd>
              </div>
              <div>
                <dt>실행</dt>
                <dd>{detail.execution_status ? execution[detail.execution_status] : '—'}</dd>
              </div>
              <div>
                <dt>검토</dt>
                <dd>{reviewStatuses[detail.review_status]}</dd>
              </div>
              <div>
                <dt>AI 불량 유형</dt>
                <dd>{detail.ai_defect_types.map((type) => defects[type]).join(', ') || '—'}</dd>
              </div>
              {detail.unknown_anomaly && (
                <div>
                  <dt>이상 근거</dt>
                  <dd>유형 미확정 이상</dd>
                </div>
              )}
              {detail.ai_evidence?.research_normal_candidate &&
                detail.ai_judgment === 'review_required' && (
                  <div>
                    <dt>연구 증거</dt>
                    <dd>
                      연구용 정상 후보 · 검출된 영역의 분류는 정상이며 이상 근거는 검토 기준 미만입니다.
                      이미지 판정은 검토 필요입니다.
                    </dd>
                  </div>
                )}
              {detail.inference_error && (
                <div>
                  <dt>추론 오류</dt>
                  <dd>
                    {detail.inference_error.code} · {detail.inference_error.message}
                  </dd>
                </div>
              )}
              {reasons.length > 0 && (
                <div>
                  <dt>판정 근거</dt>
                  <dd>
                    <ul>
                      {reasons.map((reason) => (
                        <li key={reason}>{reason}</li>
                      ))}
                    </ul>
                  </dd>
                </div>
              )}
              <div>
                <dt>판정 근거 코드</dt>
                <dd>{detail.inference_reason_codes.join(', ') || '—'}</dd>
              </div>
              <div>
                <dt>모델 번들</dt>
                <dd>{detail.bundle_id ?? '—'}</dd>
              </div>
            </dl>
            {detail.ai_evidence?.failures.length ? (
              <details>
                <summary>추론 실패 상세</summary>
                <pre className="evidence-json">
                  {JSON.stringify(detail.ai_evidence.failures, null, 2)}
                </pre>
              </details>
            ) : null}
            {detail.inference_elapsed_ms != null && (
              <p>추론 {detail.inference_elapsed_ms.toLocaleString('ko-KR')} ms</p>
            )}
            {detail.bundle_id && <Link to="/model-management">활성 모델 정보</Link>}
          </SectionCard>
          <ReviewPanel
            key={detail.id}
            detail={detail}
            timezone={system.data?.timezone}
            reload={() => void result.refetch()}
          />
        </div>
      )}
    </>
  )
}
