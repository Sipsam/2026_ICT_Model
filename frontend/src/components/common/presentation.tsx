import type { ReactNode } from 'react'
import { AlertCircle, CheckCircle2, CircleHelp, CircleMinus, Inbox, XCircle } from 'lucide-react'
import { ApiError, type Schema } from '../../lib/api'
import { Badge, Button, Card, Skeleton } from '../ui/primitives'

type Judgment = NonNullable<Schema['InspectionSummary']['ai_judgment']>
export const judgments = {
  normal: { label: '정상', tone: 'normal', icon: CheckCircle2 },
  defective: { label: '불량', tone: 'defective', icon: XCircle },
  review_required: { label: '재검토 필요', tone: 'review', icon: CircleHelp },
  inference_failed: { label: '추론 실패', tone: 'neutral', icon: AlertCircle },
} satisfies Record<Judgment, { label: string; tone: string; icon: typeof CheckCircle2 }>

export const defects = {
  cold_solder: '냉납',
  misalignment: '위치이탈',
  short: '쇼트',
  missing: '부품 누락',
  tombstone: '툼스톤',
} satisfies Record<Schema['TypeFrequency']['code'], string>
export const execution = { complete: '완료', incomplete: '불완전', failed: '실패' } satisfies Record<
  NonNullable<Schema['InspectionSummary']['execution_status']>,
  string
>
export const reviewStatuses = {
  pending: '검토 대기',
  reviewed: '검토 완료',
  optional: '선택 검토',
} satisfies Record<Schema['InspectionSummary']['review_status'], string>
export const submissionStatuses = {
  running: '처리 중',
  completed: '처리 완료',
  interrupted: '중단됨',
} satisfies Record<Schema['Submission']['state'], string>

export function JudgmentIndicator({ value }: { value: Judgment | null }) {
  const {
    icon: Icon,
    tone,
    label,
  } = value ? judgments[value] : { icon: CircleMinus, tone: 'neutral', label: '판정 없음' }
  return (
    <Badge className={`tone-${tone}`}>
      <Icon size={14} aria-hidden="true" />
      {label}
    </Badge>
  )
}

export const number = new Intl.NumberFormat('ko-KR')
const scoreNumber = new Intl.NumberFormat('ko-KR', { maximumSignificantDigits: 7 })
const percent = new Intl.NumberFormat('ko-KR', { style: 'percent', maximumFractionDigits: 1 })
export function ScoreDisplay({
  value,
  kind = 'raw',
}: {
  value: number | null | undefined
  kind?: 'raw' | 'ratio'
}) {
  if (value == null || !Number.isFinite(value)) return <span aria-label="값 없음">—</span>
  return <>{kind === 'ratio' ? percent.format(value) : scoreNumber.format(value)}</>
}

export function AgreementText({ agreement }: { agreement: Schema['Agreement'] }) {
  return (
    <>
      {agreement.rate === null ? (
        '비교 가능한 판정 쌍 없음'
      ) : (
        <ScoreDisplay value={agreement.rate} kind="ratio" />
      )}
      {' · '}
      {agreement.numerator} / {agreement.denominator}건 일치 · 표본 {agreement.sample_count}건
    </>
  )
}

export function formatTime(value: string, timeZone?: string) {
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) return '—'
  return new Intl.DateTimeFormat('ko-KR', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    timeZone,
  }).format(date)
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-header">
      <h1>{title}</h1>
      {children && <div className="actions">{children}</div>}
    </header>
  )
}

export function SectionCard({
  title,
  children,
  action,
  className = '',
}: {
  title: string
  children: ReactNode
  action?: ReactNode
  className?: string
}) {
  return (
    <Card className={className}>
      <div className="section-heading">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </Card>
  )
}

export function EmptyState({ message, children }: { message: string; children?: ReactNode }) {
  return (
    <div className="state">
      <Inbox aria-hidden="true" size={22} />
      <p>{message}</p>
      {children}
    </div>
  )
}

export function LoadingState({
  label = '불러오는 중',
  className = '',
}: {
  label?: string
  className?: string
}) {
  return (
    <div role="status" className={className}>
      <span className="sr-only">{label}</span>
      <Skeleton />
    </div>
  )
}

export function ErrorState({ error, retry }: { error: Error; retry?: () => void }) {
  return (
    <div className="state state-error" role="alert">
      <AlertCircle aria-hidden="true" size={22} />
      <p>{error instanceof ApiError ? error.message : '데이터를 불러오지 못했습니다.'}</p>
      {error instanceof ApiError && (
        <>
          <small>{[error.status, error.code].filter(Boolean).join(' · ')}</small>
          {error.requestId && <small>요청 ID {error.requestId}</small>}
        </>
      )}
      {retry && <Button onClick={retry}>다시 시도</Button>}
    </div>
  )
}
