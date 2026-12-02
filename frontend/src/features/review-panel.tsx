import { useQuery } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { SelectField } from '../components/common/fields'
import {
  defects,
  EmptyState,
  ErrorState,
  formatTime,
  JudgmentIndicator,
  LoadingState,
  SectionCard,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { useReviewMutation } from '../hooks/use-inspection-mutations'
import { api, ApiError, responseData, type Schema } from '../lib/api'
import { usePermission } from '../lib/auth'
import { keys } from '../lib/query'

type Judgment = Schema['ReviewInput']['final_judgment']
type Defect = NonNullable<Schema['ReviewInput']['final_defect_type']>

export function ReviewPanel({
  detail,
  timezone,
  reload,
}: {
  detail: Schema['InspectionDetail']
  timezone?: string
  reload: () => void
}) {
  const canReview = usePermission('review')
  const [judgment, setJudgment] = useState<Judgment | ''>(detail.human_final_judgment ?? '')
  const [defect, setDefect] = useState<Defect | ''>(detail.human_final_defect_type ?? '')
  const [note, setNote] = useState('')
  const [validation, setValidation] = useState('')
  const [revision, setRevision] = useState(detail.review_revision)
  const [confirmed, setConfirmed] = useState(false)
  const mutation = useReviewMutation(detail.id)
  const conflict = mutation.error instanceof ApiError && mutation.error.code === 'review_conflict'
  const outdated = revision !== detail.review_revision
  const blocked = conflict || outdated
  const finalType = judgment === 'defective' ? defect || null : null
  const original = detail.ai_judgment ?? detail.external_judgment ?? detail.display_judgment
  const originalTypes =
    detail.source_kind === 'direct_image'
      ? detail.ai_defect_types
      : detail.external_defect_type
        ? [detail.external_defect_type]
        : []
  const typeChanged = finalType
    ? originalTypes.length !== 1 || originalTypes[0] !== finalType
    : originalTypes.length > 0
  const noteRequired =
    !!judgment && (judgment !== original || typeChanged || (judgment === 'defective' && !finalType))
  const history = useQuery({
    queryKey: keys.reviews(detail.id),
    queryFn: async ({ signal }) => {
      const reviews: Schema['Review'][] = []
      let cursor: string | undefined
      do {
        const page = responseData(
          await api.GET('/api/v1/inspections/{id}/reviews', {
            params: { path: { id: detail.id }, query: { cursor, limit: 100 } },
            signal,
          }),
        )
        reviews.push(...page.items)
        cursor = page.next_cursor ?? undefined
      } while (cursor)
      return reviews
    },
  })

  function reloadLatest() {
    reload()
    void history.refetch()
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!judgment || blocked || !confirmed || mutation.isPending) return
    if (noteRequired && !note.trim())
      return setValidation('판정·유형 변경 또는 유형 미확정의 이유를 기록하세요.')
    setValidation('')
    mutation.mutate(
      {
        expected_revision: revision,
        final_judgment: judgment,
        final_defect_type: finalType,
        note: note.trim(),
      },
      {
        onSuccess: (review) => {
          setRevision(review.revision)
          setConfirmed(false)
          setNote('')
        },
        onError: (error) => {
          if (error instanceof ApiError && error.code === 'review_conflict') reloadLatest()
        },
      },
    )
  }
  const ai = detail.ai_judgment
  return (
    <>
      <SectionCard title="품질담당자 검토">
        <p>
          현재 최종 판정 <JudgmentIndicator value={detail.human_final_judgment} /> · 리비전{' '}
          {detail.review_revision}
        </p>
        {detail.latest_review && (
          <div>
            <p>
              최근 검토 {formatTime(detail.latest_review.reviewed_at, timezone)} ·{' '}
              {detail.latest_review.reviewer_id}
              {detail.latest_review.reviewer_user_id ? ' · 인증 계정' : ' · 과거 표시 이름'}
              {detail.latest_review.final_defect_type
                ? ` · ${defects[detail.latest_review.final_defect_type]}`
                : ''}
            </p>
            {blocked && detail.latest_review.note && (
              <p className="review-note">최신 메모 · {detail.latest_review.note}</p>
            )}
          </div>
        )}
        {!canReview && <p>현재 역할은 검토 이력을 조회할 수 있습니다.</p>}
        {canReview && (
          <form
            className="workflow"
            onSubmit={save}
            onChange={() => {
              setConfirmed(false)
              setValidation('')
            }}
          >
            <fieldset disabled={mutation.isPending}>
              {(ai === 'normal' || ai === 'defective') && detail.execution_status === 'complete' && (
                <Button
                  onClick={() => {
                    setJudgment(ai)
                    setDefect(
                      ai === 'defective' && detail.ai_defect_types.length === 1
                        ? (detail.ai_defect_types[0] ?? '')
                        : '',
                    )
                    setConfirmed(false)
                  }}
                >
                  AI 판정으로 입력
                </Button>
              )}
              <div className="form-grid">
                <SelectField
                  label="최종 판정"
                  value={judgment}
                  required
                  onChange={(event) => {
                    const value = event.target.value as Judgment | ''
                    setJudgment(value)
                    if (value !== 'defective') setDefect('')
                  }}
                >
                  <option value="">선택</option>
                  <option value="normal">정상</option>
                  <option value="defective">불량</option>
                </SelectField>
                {judgment === 'defective' && (
                  <SelectField
                    label="최종 불량 유형"
                    value={defect}
                    onChange={(event) => setDefect(event.target.value as Defect | '')}
                  >
                    <option value="">유형 미확정</option>
                    {Object.entries(defects).map(([key, name]) => (
                      <option key={key} value={key}>
                        {name}
                      </option>
                    ))}
                  </SelectField>
                )}
              </div>
              <label className="field">
                검토 메모 {noteRequired && '(변경 이유 필수)'}
                <textarea
                  className="control"
                  aria-required={noteRequired}
                  rows={3}
                  maxLength={4000}
                  value={note}
                  onChange={(event) => setNote(event.target.value)}
                />
              </label>
            </fieldset>
            {validation && (
              <p className="field-error" role="alert">
                {validation}
              </p>
            )}
            {mutation.error && <ErrorState error={mutation.error} />}
            {blocked && (
              <div className="actions">
                <p>
                  검토가 변경되었습니다. 최신 판정과 검토 이력을 비교한 뒤 현재 입력을 적용할 리비전을
                  선택하세요.
                </p>
                <Button onClick={reloadLatest}>최신 검토 불러오기</Button>
                {outdated && (
                  <Button
                    onClick={() => {
                      setRevision(detail.review_revision)
                      mutation.reset()
                      setConfirmed(false)
                    }}
                  >
                    리비전 {detail.review_revision} 기준으로 계속
                  </Button>
                )}
              </div>
            )}
            <div className="actions">
              <label>
                <input
                  type="checkbox"
                  checked={confirmed}
                  disabled={blocked || mutation.isPending}
                  onChange={(event) => {
                    event.stopPropagation()
                    setConfirmed(event.target.checked)
                  }}
                />{' '}
                최종 판정을 새 검토 이력으로 저장합니다.
              </label>
              <Button
                primary
                type="submit"
                disabled={!confirmed || !judgment || blocked || mutation.isPending}
              >
                {mutation.isPending ? '저장 중' : '검토 저장'}
              </Button>
            </div>
            {mutation.isSuccess && <p role="status">검토 리비전 {mutation.data.revision} 저장</p>}
          </form>
        )}
      </SectionCard>
      <SectionCard title="검토 변경 이력">
        {history.isPending && <LoadingState />}
        {history.error && <ErrorState error={history.error} retry={() => void history.refetch()} />}
        {history.data &&
          (history.data.length ? (
            <ol className="taxonomy-list">
              {history.data.map((review) => (
                <li key={review.revision}>
                  <div>
                    <strong>리비전 {review.revision}</strong> ·{' '}
                    <JudgmentIndicator value={review.final_judgment} /> ·{' '}
                    {review.final_defect_type ? defects[review.final_defect_type] : '유형 없음'}
                  </div>
                  <small>
                    {formatTime(review.reviewed_at, timezone)} · {review.reviewer_id}
                    {review.reviewer_user_id
                      ? ` · 계정 ${review.reviewer_user_id}`
                      : ' · 과거 표시 이름'}
                  </small>
                  {review.note && <p className="review-note">{review.note}</p>}
                </li>
              ))}
            </ol>
          ) : (
            <EmptyState message="저장된 검토가 없습니다." />
          ))}
      </SectionCard>
    </>
  )
}
