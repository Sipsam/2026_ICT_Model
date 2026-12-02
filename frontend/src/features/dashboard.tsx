import { useQuery } from '@tanstack/react-query'
import {
  CalendarDays,
  CheckCircle2,
  CircleHelp,
  ClipboardList,
  Percent,
  Upload,
  XCircle,
} from 'lucide-react'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { useState } from 'react'
import { Link } from 'react-router'
import { inspectionImage, type Filters, type Schema } from '../lib/api'
import { catalogQuery, dashboardQuery, inspectionQuery, systemQuery } from '../lib/query'
import { SelectField } from '../components/common/fields'
import { FilterForm, filterSearch } from '../components/common/inspection-filters'
import {
  EmptyState,
  ErrorState,
  formatTime,
  JudgmentIndicator,
  LoadingState,
  number,
  PageHeader,
  ScoreDisplay,
  SectionCard,
} from '../components/common/presentation'
import { InspectionThumbnail, OriginalImageOverlay } from '../components/inspection/original-image'
import { DefectDistribution, InspectionTrend, TopDefects } from '../components/charts/charts'
import { DataTable } from '../components/tables/data-table'
import { Button, Card } from '../components/ui/primitives'
import { historyColumns } from './history'

function historyLink(filters: Filters, judgment?: string) {
  const query = filterSearch(filters ?? {})
  if (judgment === 'review_required') query.set('review_status', 'pending')
  else if (judgment) query.set('judgment', judgment)
  return { pathname: '/data-management', search: query.toString() }
}

function RecentImage({ row }: { row: Schema['InspectionSummary'] }) {
  const detail = useQuery(inspectionQuery(row.id))
  const image = detail.data?.image
  const objects = detail.data?.ai_evidence?.objects
  const src = inspectionImage(row.id)
  const alt = `${row.product.name} 검사 이미지`
  return image && objects?.length ? (
    <OriginalImageOverlay
      src={src}
      alt={alt}
      width={image.width}
      height={image.height}
      objects={objects}
      compact
    />
  ) : (
    <InspectionThumbnail src={src} alt={alt} />
  )
}

function Kpis({ data, filters }: { data: Schema['Summary']; filters: Filters }) {
  const agreement = data.ai_human_agreement
  const items = [
    { key: 'total', title: '총 검사 건수', icon: ClipboardList, color: 'neutral', value: data.total },
    { key: 'normal', title: '정상 판정', icon: CheckCircle2, color: 'normal', value: data.normal },
    { key: 'defective', title: '불량 판정', icon: XCircle, color: 'defective', value: data.defective },
    {
      key: 'review_required',
      title: '재검토 필요',
      icon: CircleHelp,
      color: 'review',
      value: data.review_required,
    },
  ]
  return (
    <div className="kpi-grid">
      {items.map(({ key, title, value, color, icon: Icon }) => (
        <Card className="kpi" key={key}>
          <Link className="kpi-link" to={historyLink(filters, key === 'total' ? undefined : key)}>
            <span className={`kpi-icon tone-${color}`}>
              <Icon size={18} aria-hidden="true" />
            </span>
            <div>
              <h2>{title}</h2>
              <strong>{number.format(value)}</strong>
              <small>
                {key === 'total'
                  ? '조회 범위 내 검사'
                  : key === 'review_required'
                    ? '검토 대기 목록 열기'
                    : `전체 ${number.format(data.total)}건 중`}
              </small>
            </div>
          </Link>
        </Card>
      ))}
      <Card className="kpi">
        <div className="kpi-link">
          <span className="kpi-icon agreement-icon">
            <Percent size={18} aria-hidden="true" />
          </span>
          <div>
            <h2>AI·사람 판정 일치율</h2>
            <strong>
              <ScoreDisplay value={agreement.rate} kind="ratio" />
            </strong>
            <small>
              {agreement.denominator ? (
                `${agreement.numerator} / ${agreement.denominator}쌍 일치 · 표본 ${agreement.sample_count}건`
              ) : (
                <>
                  <span>비교 가능한 판정 쌍 없음</span> · 0 / 0건 · 표본 {agreement.sample_count}건
                </>
              )}
            </small>
          </div>
        </div>
      </Card>
    </div>
  )
}

function UploadMenu() {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <Button primary>
          <Upload size={16} aria-hidden="true" /> 업로드
        </Button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="end" sideOffset={5} className="action-menu">
          <DropdownMenu.Item asChild>
            <Link to="/inspection-management">검사 이미지</Link>
          </DropdownMenu.Item>
          <DropdownMenu.Item asChild>
            <Link to="/data-import">CSV / Excel</Link>
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  )
}

export function Dashboard() {
  const [duration, setDuration] = useState('default')
  const [range, setRange] = useState<Pick<NonNullable<Filters>, 'from' | 'to'>>({})
  const [product, setProduct] = useState('')
  const filters = { ...range, product_code: product || undefined }
  const result = useQuery(dashboardQuery(filters))
  const products = useQuery(catalogQuery('products', false))
  const system = useQuery(systemQuery)
  const data = result.data
  const timezone = system.data?.timezone
  const panel = (children: React.ReactNode) => {
    if (result.isError) return <div className="state">대시보드 조회 실패</div>
    return result.isPending ? <LoadingState /> : children
  }
  return (
    <>
      <PageHeader title="AI 기반 반도체·전자부품 외관불량 판정 대시보드">
        <CalendarDays size={17} className="calendar-icon" aria-hidden="true" />
        <SelectField
          label="기간"
          value={duration}
          onChange={(event) => {
            const option = event.target.value
            setDuration(option)
            if (option === 'custom') return
            const to = Date.now()
            setRange(
              option === 'default'
                ? {}
                : {
                    from: new Date(to - Number(option) * 86_400_000).toISOString(),
                    to: new Date(to).toISOString(),
                  },
            )
          }}
        >
          <option value="default">기본 기간</option>
          <option value="7">최근 7일</option>
          <option value="30">최근 30일</option>
          <option value="custom">직접 지정</option>
        </SelectField>
        <SelectField
          label="제품"
          value={product}
          onChange={(event) => setProduct(event.target.value)}
          disabled={products.isPending || products.isError}
        >
          <option value="">
            {products.isPending ? '조회 중' : products.isError ? '조회 실패' : '전체 제품'}
          </option>
          {products.data?.map((item) => (
            <option key={item.id} value={item.code}>
              {item.name}
              {item.active ? '' : ' · 비활성'}
            </option>
          ))}
        </SelectField>
        <UploadMenu />
      </PageHeader>
      {duration === 'custom' && (
        <SectionCard title="기간·제품 직접 지정">
          <FilterForm
            key={filterSearch(filters).toString()}
            filters={filters}
            apply={(next) => {
              setRange({ from: next.from, to: next.to })
              setProduct(next.product_code ?? '')
            }}
          />
        </SectionCard>
      )}
      {products.isError && <ErrorState error={products.error} retry={() => void products.refetch()} />}
      {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
      {result.isPending && (
        <div className="kpi-grid">
          {Array.from({ length: 5 }, (_, index) => (
            <LoadingState key={index} className="card" />
          ))}
        </div>
      )}
      {!result.isError && data && <Kpis data={data.summary} filters={filters} />}
      <div className="dashboard-grid">
        <SectionCard
          title="최근 검사 이미지 및 판정"
          className="span-7"
          action={<Link to={historyLink(filters)}>검사 결과</Link>}
        >
          {panel(
            data &&
              (data.recent_inspections.length ? (
                <ul className="recent-images">
                  {data.recent_inspections.slice(0, 5).map((row) => (
                    <li key={row.id}>
                      <Link to={`/results/${encodeURIComponent(row.id)}`}>
                        <RecentImage row={row} />
                        <JudgmentIndicator value={row.display_judgment} />
                        <strong>{row.product.name}</strong>
                        <small>{formatTime(row.inspected_at, timezone)}</small>
                      </Link>
                    </li>
                  ))}
                </ul>
              ) : (
                <EmptyState message="표시할 검사 이미지가 없습니다.">
                  <Link to="/inspection-management">검사 관리로 이동</Link>
                </EmptyState>
              )),
          )}
        </SectionCard>
        <SectionCard title="불량 유형별 분포" className="span-5">
          {panel(data && <DefectDistribution distribution={data.distribution} />)}
        </SectionCard>
        <SectionCard title="기간별 검사 결과 추이" className="span-4">
          {panel(data && <InspectionTrend items={data.trend} timezone={timezone} />)}
        </SectionCard>
        <SectionCard title="불량 유형 TOP 5" className="span-3">
          {panel(data && <TopDefects items={data.top_defects} />)}
        </SectionCard>
        <SectionCard
          title="최근 검사 이력"
          className="span-5"
          action={<Link to={historyLink(filters)}>전체 보기</Link>}
        >
          {panel(
            data && (
              <DataTable
                rows={data.recent_history.slice(0, 5)}
                columns={historyColumns(timezone, true)}
                getRowId={(row) => row.id}
                label="최근 검사 이력"
                empty="조회 기간에 검사 기록이 없습니다."
              />
            ),
          )}
        </SectionCard>
      </div>
    </>
  )
}
