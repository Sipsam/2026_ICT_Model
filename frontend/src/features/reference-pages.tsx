import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'
import { DefectDistribution, InspectionTrend } from '../components/charts/charts'
import {
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  ScoreDisplay,
  SectionCard,
} from '../components/common/presentation'
import { api, responseData } from '../lib/api'
import { catalogQuery, keys, systemQuery } from '../lib/query'

export function ImportPage() {
  return (
    <>
      <PageHeader title="데이터 입력" />
      <SectionCard title="CSV / Excel 가져오기">
        <p>Step 15에서 파일 선택, 열·값 매핑, 행 검증과 확정 화면을 제공할 예정입니다.</p>
      </SectionCard>
    </>
  )
}

export function DefectTypesPage() {
  const result = useQuery({
    queryKey: keys.stats('defect-types', {}),
    queryFn: ({ signal }) => api.GET('/api/v1/defect-types', { signal }).then(responseData),
  })
  return (
    <>
      <PageHeader title="불량 유형 관리" />
      <SectionCard title="대표 불량 유형">
        {result.isPending && <LoadingState />}
        {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
        {result.data && (
          <>
            <ul className="taxonomy-list">
              {result.data.types.map((item) => (
                <li key={item.code}>
                  {item.name} <small>{item.code}</small>
                </li>
              ))}
            </ul>
            <DefectDistribution distribution={result.data} />
          </>
        )}
      </SectionCard>
    </>
  )
}

export function AnalyticsPage() {
  const result = useQuery({
    queryKey: keys.stats('analytics', {}),
    queryFn: ({ signal }) => api.GET('/api/v1/analytics', { signal }).then(responseData),
  })
  const system = useQuery(systemQuery)
  return (
    <>
      <PageHeader title="통계 분석" />
      <SectionCard title="검사량 및 판정 비교">
        {result.isPending && <LoadingState />}
        {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
        {result.data && (
          <>
            <p>
              검토 적체 {result.data.review_backlog}건 · AI·사람 판정 일치율{' '}
              <ScoreDisplay value={result.data.ai_human_agreement.rate} kind="ratio" /> (
              {result.data.ai_human_agreement.denominator}쌍)
            </p>
            <InspectionTrend items={result.data.volume} timezone={system.data?.timezone} />
          </>
        )}
      </SectionCard>
      <p className="scope-note">제품·공정별 반복 발생 분석 화면은 Step 15에서 제공됩니다.</p>
    </>
  )
}

export function ModelsPage() {
  const model = useQuery({
    queryKey: keys.models,
    queryFn: ({ signal }) => api.GET('/v1/models', { signal }).then(responseData),
  })
  return (
    <>
      <PageHeader title="모델 관리" />
      <SectionCard title="활성 모델 번들">
        {model.isPending && <LoadingState />}
        {model.isError && <ErrorState error={model.error} retry={() => void model.refetch()} />}
        {model.data && (
          <dl className="definition-list">
            <div>
              <dt>번들 ID</dt>
              <dd>{model.data.bundle_id}</dd>
            </div>
            <div>
              <dt>엔진</dt>
              <dd>{model.data.engine}</dd>
            </div>
            <div>
              <dt>모델 구성</dt>
              <dd>{Object.keys(model.data.models).join(', ') || '—'}</dd>
            </div>
            <div>
              <dt>사용 자격</dt>
              <dd>
                {model.data.research_only ? '연구 전용' : '—'} ·{' '}
                {model.data.deployment_eligible ? '배포 가능' : '배포 자격 없음'}
              </dd>
            </div>
          </dl>
        )}
      </SectionCard>
    </>
  )
}

function CatalogList({ kind, title }: { kind: 'products' | 'processes'; title: string }) {
  const query = useQuery(catalogQuery(kind))
  return (
    <SectionCard title={title}>
      {query.isPending && <LoadingState />}
      {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
      {query.data &&
        (query.data.length ? (
          <ul className="taxonomy-list">
            {query.data.map((item) => (
              <li key={item.id}>
                {item.name} <small>{item.code}</small>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState message="활성 항목이 없습니다." />
        ))}
    </SectionCard>
  )
}

export function SettingsPage() {
  const system = useQuery(systemQuery)
  return (
    <>
      <PageHeader title="설정" />
      <div className="detail-grid">
        <CatalogList kind="products" title="제품" />
        <CatalogList kind="processes" title="공정" />
        <SectionCard title="애플리케이션 런타임">
          {system.isPending && <LoadingState />}
          {system.isError && <ErrorState error={system.error} retry={() => void system.refetch()} />}
          {system.data && (
            <dl className="definition-list">
              <div>
                <dt>시간대</dt>
                <dd>{system.data.timezone}</dd>
              </div>
              <div>
                <dt>API 버전</dt>
                <dd>{system.data.app_version}</dd>
              </div>
            </dl>
          )}
        </SectionCard>
      </div>
      <p className="scope-note">제품·공정의 등록 및 수정은 Step 15에서 제공됩니다.</p>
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
