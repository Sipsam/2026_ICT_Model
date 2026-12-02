import { z } from 'zod'
import { Link, useSearchParams } from 'react-router'
import { TextField } from '../components/common/fields'
import {
  ErrorState,
  LoadingState,
  PageHeader,
  SectionCard,
  submissionStatuses,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { publicErrorMessage } from '../lib/api'
import { useSchemaForm } from '../lib/forms'
import { isSubmissionId, lastSubmission, submissionLink, useSubmission } from '../lib/submission'

const lookup = z.object({ id: z.string().trim().refine(isSubmissionId, '제출 ID(UUID)를 입력하세요.') })

export function SubmissionPage() {
  const [search, setSearch] = useSearchParams()
  const id = search.get('submission') ?? ''
  const latest = lastSubmission()
  const form = useSchemaForm(lookup, { id: id || latest })
  const result = useSubmission(id)
  const submission = result.data?.data
  return (
    <>
      <PageHeader title="검사 관리" />
      <SectionCard title="제출 상태 조회">
        <form
          className="lookup-form"
          onSubmit={form.handleSubmit(({ id }) => setSearch({ submission: id }))}
          noValidate
        >
          <TextField
            label="제출 ID"
            error={form.formState.errors.id?.message}
            {...form.register('id')}
          />
          <Button primary type="submit">
            상태 조회
          </Button>
        </form>
        {isSubmissionId(latest) && latest !== id && (
          <Link to={submissionLink(latest)}>이 브라우저의 최근 제출 확인</Link>
        )}
        {id && !isSubmissionId(id) && <p role="alert">유효한 제출 ID가 필요합니다.</p>}
        {isSubmissionId(id) && result.isPending && <LoadingState />}
        {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
        {submission && (
          <div className="submission-summary">
            <p role="status">
              {submissionStatuses[submission.state]} · 처리 {submission.completed_count} /{' '}
              {submission.item_count}건
            </p>
            {submission.items.length > 0 && (
              <ol className="submission-items">
                {submission.items.map((item) => (
                  <li key={item.index}>
                    항목 {item.index + 1} ·{' '}
                    {item.inspection_id ? (
                      <Link to={`/results/${encodeURIComponent(item.inspection_id)}`}>검사 상세</Link>
                    ) : (
                      '저장된 검사 없음'
                    )}
                    {item.error && (
                      <>
                        {' '}
                        · {item.error.code} · {publicErrorMessage(item.error, '항목 처리 오류')}
                      </>
                    )}
                  </li>
                ))}
              </ol>
            )}
          </div>
        )}
      </SectionCard>
      <p className="scope-note">단건·배치 이미지 제출 화면은 Step 15에서 제공됩니다.</p>
    </>
  )
}
