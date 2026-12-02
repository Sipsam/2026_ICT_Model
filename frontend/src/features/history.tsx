import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'
import type { ColumnDef } from '@tanstack/react-table'
import { inspectionImage, type InspectionFilters, type Schema } from '../lib/api'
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
  return columns
}

export function HistoryPage({ management = false }: { management?: boolean }) {
  const [search, setSearch] = useSearchParams()
  const value = search.get('judgment')
  const judgment =
    value && Object.hasOwn(judgments, value) ? (value as keyof typeof judgments) : undefined
  const [paging, setPaging] = useState<{ scope: string; cursors: string[] }>({ scope: '', cursors: [] })
  const scope = search.toString()
  const cursors = paging.scope === scope ? paging.cursors : []
  const filters: InspectionFilters = {
    judgment,
    product_code: search.get('product_code') ?? undefined,
    from: search.get('from') ?? undefined,
    to: search.get('to') ?? undefined,
    limit: 25,
    cursor: cursors.at(-1),
  }
  const result = useQuery(inspectionPageQuery(filters))
  const system = useQuery(systemQuery)
  const next = result.data?.next_cursor

  return (
    <>
      <PageHeader title={management ? '데이터 관리' : '검사 결과'}>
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
        {['product_code', 'from', 'to'].some((key) => search.has(key)) && (
          <Link to="?">기간·제품 조건 해제</Link>
        )}
      </PageHeader>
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
      <p className="scope-note">
        {management
          ? '추가 필터와 내보내기 화면은 Step 15에서 제공됩니다.'
          : '검토 및 수정 화면은 Step 15에서 제공됩니다.'}
      </p>
    </>
  )
}

export function InspectionDetail() {
  const { inspectionId = '' } = useParams()
  const result = useQuery(inspectionQuery(inspectionId))
  const system = useQuery(systemQuery)
  const detail = result.data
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
                <dt>사람 최종판정</dt>
                <dd>
                  <JudgmentIndicator value={detail.human_final_judgment} />
                </dd>
              </div>
              <div>
                <dt>외부 이력 판정</dt>
                <dd>
                  <JudgmentIndicator value={detail.external_judgment} />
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
              {detail.ai_evidence?.research_normal_candidate && (
                <div>
                  <dt>연구 증거</dt>
                  <dd>연구용 정상 후보</dd>
                </div>
              )}
              {detail.inference_error && (
                <div>
                  <dt>추론 오류</dt>
                  <dd>{detail.inference_error.code}</dd>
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
            <p className="scope-note">최종판정 저장은 Step 15에서 제공됩니다.</p>
          </SectionCard>
        </div>
      )}
    </>
  )
}
