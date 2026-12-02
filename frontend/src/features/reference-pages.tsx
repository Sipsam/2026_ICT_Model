import { useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router'
import { DefectDistribution, InspectionTrend } from '../components/charts/charts'
import { FilterForm, filterSearch, filtersFromSearch } from '../components/common/inspection-filters'
import {
  AgreementText,
  defects,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  SectionCard,
} from '../components/common/presentation'
import { api, responseData, type InspectionFilters } from '../lib/api'
import { keys, systemQuery } from '../lib/query'
export { SettingsPage } from './settings-page'

const definitions = {
  cold_solder: '납이 접합면에 충분히 젖지 않아 형성된 접합 불량',
  misalignment: '부품이 지정된 패드 위치나 방향에서 벗어남',
  short: '분리되어야 할 단자나 패드가 납으로 연결됨',
  missing: '실장해야 할 부품이 해당 위치에 없음',
  tombstone: '부품 한쪽 단자가 패드에서 들려 부품이 세워짐',
}

function useScope() {
  const [search, setSearch] = useSearchParams()
  return {
    scope: search.toString(),
    filters: filtersFromSearch(search),
    apply: (next: InspectionFilters) => setSearch(filterSearch(next)),
  }
}

export function DefectTypesPage() {
  const { scope, filters, apply } = useScope()
  const result = useQuery({
    queryKey: keys.stats('defect-types', filters),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/defect-types', { params: { query: filters }, signal }).then(responseData),
  })
  const related = (code: InspectionFilters['defect_type']) => ({
    pathname: '/data-management',
    search: filterSearch({ ...filters, defect_type: code }).toString(),
  })
  return (
    <>
      <PageHeader title="불량 유형 관리" />
      <SectionCard title="집계 필터">
        <FilterForm key={scope} filters={filters} apply={apply} />
      </SectionCard>
      <SectionCard title="대표 불량 유형">
        {result.isPending && <LoadingState />}
        {result.error && <ErrorState error={result.error} retry={() => void result.refetch()} />}
        {result.data && (
          <>
            <ul className="taxonomy-list">
              {result.data.types.map((item) => (
                <li key={item.code}>
                  <strong>
                    <Link to={related(item.code)}>{item.name}</Link>
                  </strong>{' '}
                  <small>
                    {item.code} · {item.count}회
                  </small>
                  <p>{definitions[item.code]}</p>
                </li>
              ))}
            </ul>
            <div className="actions">
              <Link to={related('unknown_anomaly')}>
                유형 미확정 이상 신호 {result.data.unknown_anomaly_inspection_count}건
              </Link>
              <Link to={related('unspecified')}>
                대표 유형 미지정·기타 불량 {result.data.untyped_inspection_count}건
              </Link>
            </div>
            <DefectDistribution distribution={result.data} />
          </>
        )}
      </SectionCard>
    </>
  )
}

function CountsTable({
  label,
  headings,
  rows,
}: {
  label: string
  headings: string[]
  rows: (string | number)[][]
}) {
  if (!rows.length) return <EmptyState message="조회 범위에 해당 기록이 없습니다." />
  return (
    <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
      <table>
        <caption className="sr-only">{label}</caption>
        <thead>
          <tr>
            {headings.map((text) => (
              <th key={text} scope="col">
                {text}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {row.map((value, cell) => (
                <td key={cell}>{value}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function AnalyticsPage() {
  const { scope, filters, apply } = useScope()
  const result = useQuery({
    queryKey: keys.stats('analytics', filters),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/analytics', { params: { query: filters }, signal }).then(responseData),
  })
  const distribution = useQuery({
    queryKey: keys.stats('defect-types', filters),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/defect-types', { params: { query: filters }, signal }).then(responseData),
  })
  const system = useQuery(systemQuery)
  const data = result.data
  const defectDays = new Map(
    data?.defect_trend.map((row) => [`${row.date}/${row.defect_type}`, row.count]),
  )
  return (
    <>
      <PageHeader title="통계 분석" />
      <SectionCard title="집계 필터">
        <FilterForm key={scope} filters={filters} apply={apply} />
      </SectionCard>
      {result.isPending && <LoadingState />}
      {result.error && <ErrorState error={result.error} retry={() => void result.refetch()} />}
      {data && (
        <>
          <SectionCard title="검사량 및 판정 비교">
            <p>
              검사 {data.volume.reduce((total, day) => total + day.total, 0)}건 · 검토 적체{' '}
              {data.review_backlog}건
            </p>
            <p>
              AI·사람 판정 일치율 <AgreementText agreement={data.ai_human_agreement} />
            </p>
            <InspectionTrend items={data.volume} timezone={system.data?.timezone} />
          </SectionCard>
          <div className="detail-grid">
            {(
              [
                ['제품', data.by_product],
                ['공정', data.by_process],
              ] as const
            ).map(([title, rows]) => (
              <SectionCard key={title} title={`${title}별 검사 건수`}>
                <CountsTable
                  label={`${title}별 집계`}
                  headings={['코드', '검사', '정상', '불량', '검토 대기']}
                  rows={rows.map((row) => [
                    row.code,
                    row.total,
                    row.normal,
                    row.defective,
                    row.review_backlog,
                  ])}
                />
              </SectionCard>
            ))}
          </div>
          <SectionCard title="불량 유형별 빈도">
            <p>한 검사에 여러 유형이 기록되면 유형별로 한 번씩 집계합니다.</p>
            {distribution.isPending && <LoadingState />}
            {distribution.error && (
              <ErrorState error={distribution.error} retry={() => void distribution.refetch()} />
            )}
            {distribution.data && (
              <>
                <DefectDistribution distribution={distribution.data} />
                <p>대표 불량 유형을 가진 영역 {distribution.data.known_defect_region_count}개</p>
              </>
            )}
          </SectionCard>
          <SectionCard title="불량 발생 추이">
            <details open={data.volume.length <= 14}>
              <summary>일별 불량 유형 발생 표</summary>
              <CountsTable
                label="일별 불량 유형 발생"
                headings={['일자', ...Object.values(defects)]}
                rows={data.volume.map((day) => [
                  day.date,
                  ...Object.keys(defects).map((code) => defectDays.get(`${day.date}/${code}`) ?? '—'),
                ])}
              />
            </details>
          </SectionCard>
          <SectionCard title="반복 발생 패턴">
            <CountsTable
              label="반복 발생"
              headings={['제품', '공정', '유형', '발생', '발생 일수', '최근 발생일']}
              rows={data.recurrence
                .filter((row) => row.occurrence_count > 1)
                .map((row) => [
                  row.product_code,
                  row.process_code,
                  defects[row.defect_type],
                  row.occurrence_count,
                  row.occurrence_days,
                  row.last_occurrence,
                ])}
            />
          </SectionCard>
        </>
      )}
    </>
  )
}

export function ModelsPage() {
  const system = useQuery(systemQuery)
  const ready = system.data?.model.status === 'ready'
  const model = useQuery({
    queryKey: [...keys.models, system.data?.model.bundle_id],
    enabled: ready,
    queryFn: ({ signal }) => api.GET('/v1/models', { signal }).then(responseData),
  })
  const bundle = model.data
  return (
    <>
      <PageHeader title="모델 관리" />
      <SectionCard title="활성 모델 번들">
        {(system.isPending || (ready && model.isPending)) && <LoadingState />}
        {system.error && <ErrorState error={system.error} retry={() => void system.refetch()} />}
        {model.error && <ErrorState error={model.error} retry={() => void model.refetch()} />}
        {system.data && (
          <p role="status">
            {ready
              ? '모델 준비됨'
              : `모델 준비 안 됨${system.data.model.error ? ` · ${system.data.model.error}` : ''}`}
          </p>
        )}
        {ready && bundle && (
          <>
            <dl className="definition-list">
              <div>
                <dt>번들 유형</dt>
                <dd>{bundle.source_research_bundle_id ? 'Portable' : 'Research'}</dd>
              </div>
              <div>
                <dt>번들 ID</dt>
                <dd>{bundle.bundle_id}</dd>
              </div>
              <div>
                <dt>원본 Research Bundle ID</dt>
                <dd>{bundle.source_research_bundle_id ?? '—'}</dd>
              </div>
              <div>
                <dt>추론 엔진</dt>
                <dd>{bundle.engine}</dd>
              </div>
              <div>
                <dt>런타임 프로필 ID</dt>
                <dd>{bundle.profile_identity}</dd>
              </div>
              <div>
                <dt>연구 전용</dt>
                <dd>{bundle.research_only ? '예' : '아니요'}</dd>
              </div>
              <div>
                <dt>배포 적격</dt>
                <dd>{bundle.deployment_eligible ? '예' : '아니요'}</dd>
              </div>
              <div>
                <dt>재배포 검증</dt>
                <dd>
                  {bundle.redistribution_verified == null
                    ? '정보 없음'
                    : bundle.redistribution_verified
                      ? '확인'
                      : '미검증'}
                </dd>
              </div>
            </dl>
            {Object.entries(bundle.models).map(([family, metadata]) => (
              <details key={family}>
                <summary>
                  {{ detection: '위치 탐지', classification: '분류', anomaly: '이상 탐지' }[family] ??
                    family}{' '}
                  · {typeof metadata.id === 'string' ? metadata.id : family}
                  {typeof metadata.scale === 'string' ? ` (${metadata.scale})` : ''}
                </summary>
                <pre className="evidence-json">{JSON.stringify(metadata, null, 2)}</pre>
              </details>
            ))}
          </>
        )}
      </SectionCard>
      <SectionCard title="지원 불량 유형 및 점수">
        <p>{Object.values(defects).join(' · ')}</p>
        <p>
          탐지 점수는 검사 영역 위치의 근거입니다. 분류 점수는 모델의 클래스 출력이며, 보정 분류 점수는
          불량 근거입니다. 원시 이상 점수는 모델 척도이고 정상 분위수는 정상 참조 분포에서의 상대
          위치입니다.
        </p>
        <p>PCB SMT 접합부 연구용입니다. 새 제품, 공정 또는 촬영 조건에는 별도의 검증이 필요합니다.</p>
      </SectionCard>
    </>
  )
}

export function NotFound() {
  return (
    <>
      <PageHeader title="페이지를 찾을 수 없습니다" />
      <Link to="/">대시보드로 이동</Link>
    </>
  )
}
