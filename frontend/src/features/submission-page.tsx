import { useMutationState, useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import { z } from 'zod'
import { SelectField, TextField } from '../components/common/fields'
import {
  ErrorState,
  LoadingState,
  PageHeader,
  SectionCard,
  submissionStatuses,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { useRetryWindow } from '../hooks/use-retry-window'
import { mebibytes, publicErrorMessage } from '../lib/api'
import { browserLocalTimestamp, useSchemaForm } from '../lib/forms'
import { catalogQuery, systemQuery } from '../lib/query'
import {
  clearSubmission,
  isSubmissionId,
  useLatestSubmission,
  useSubmission,
  useSubmitImages,
} from '../lib/submission'

const lookupSchema = z.object({
  id: z.string().trim().refine(isSubmissionId, '제출 ID(UUID)를 확인하세요.'),
})

function Preview({ file }: { file: File }) {
  const [url, setUrl] = useState('')
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const src = URL.createObjectURL(file)
    setUrl(src)
    return () => URL.revokeObjectURL(src)
  }, [file])
  if (failed) return <span className="thumbnail-missing">미리보기 없음</span>
  return url && <img className="thumbnail" src={url} alt={file.name} onError={() => setFailed(true)} />
}

export function SubmissionPage() {
  const [search, setSearch] = useSearchParams()
  const latest = useLatestSubmission()
  const id = search.get('submission') ?? latest
  const result = useSubmission(id, id !== latest)
  const submission = result.data?.data
  const lookup = useSchemaForm(lookupSchema, { id: '' })
  const [files, setFiles] = useState<{ file: File; id: string; source: string }[]>([])
  const [validation, setValidation] = useState('')
  const retry = useRef({ fingerprint: '', key: '' })
  const send = useSubmitImages()
  const sending =
    useMutationState({ filters: { mutationKey: ['submit-images'], status: 'pending' } }).length > 0
  const waiting = useRetryWindow(send.error)
  const products = useQuery(catalogQuery('products'))
  const processes = useQuery(catalogQuery('processes'))
  const system = useQuery(systemQuery)
  const { max_image_bytes, max_image_pixels, max_batch_size, max_request_bytes, max_dimension } =
    system.data?.limits ?? {}
  const limits =
    max_image_bytes && max_batch_size && max_request_bytes
      ? { max_image_bytes, max_batch_size, max_request_bytes, max_image_pixels, max_dimension }
      : null
  const locked =
    sending ||
    waiting ||
    submission?.state === 'running' ||
    (!!id && result.isPending && isSubmissionId(id))

  function add(incoming: FileList) {
    if (locked || !limits || system.data?.model.status !== 'ready') return
    const added = [...incoming]
    const all = [...files.map(({ file }) => file), ...added]
    const invalid = added.find(
      (file) =>
        !['image/png', 'image/jpeg'].includes(file.type) ||
        !file.size ||
        file.size > limits.max_image_bytes,
    )
    if (invalid) return setValidation(`${invalid.name} · JPEG/PNG 형식과 파일 크기를 확인하세요.`)
    if (
      all.length > limits.max_batch_size ||
      all.reduce((size, file) => size + file.size, 0) >= limits.max_request_bytes
    )
      return setValidation('배치 파일 개수 또는 요청 크기 제한을 초과했습니다.')
    setFiles([...files, ...added.map((file) => ({ file, id: crypto.randomUUID(), source: '' }))])
    setValidation('')
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (locked || !files.length || !limits) return
    const form = new FormData(event.currentTarget)
    const inspectedAt = browserLocalTimestamp(String(form.get('time')))
    if (!inspectedAt) return setValidation('검사 일시를 확인하세요.')
    const items = files.map(({ source }) => ({
      product_code: String(form.get('product')),
      process_code: String(form.get('process')),
      inspected_at: inspectedAt,
      source_id: source.trim() || null,
    }))
    const fingerprint = JSON.stringify([files.map(({ id }) => id), items])
    if (retry.current.fingerprint !== fingerprint)
      retry.current = { fingerprint, key: crypto.randomUUID() }
    setValidation('')
    send.mutate(
      { images: files.map(({ file }) => file), details: { items }, key: retry.current.key },
      {
        onSuccess: (snapshot) => setSearch({ submission: snapshot.data.id }),
      },
    )
  }

  return (
    <>
      <PageHeader title="검사 관리" />
      <SectionCard title="단건·배치 이미지 제출">
        <p className="scope-note">
          JPEG / PNG{' '}
          {limits &&
            `· 최대 ${limits.max_batch_size}장 · 파일당 ${mebibytes(limits.max_image_bytes)} · 요청 ${mebibytes(limits.max_request_bytes)} · 최대 변 길이 ${limits.max_dimension} px · 최대 ${limits.max_image_pixels?.toLocaleString()} 픽셀`}
        </p>
        {system.isPending && <LoadingState />}
        {system.data?.model.status === 'not_ready' && (
          <p role="status">모델이 준비되면 이미지를 제출할 수 있습니다.</p>
        )}
        {[system, products, processes].map(
          (query, index) =>
            query.error && (
              <ErrorState key={index} error={query.error} retry={() => void query.refetch()} />
            ),
        )}
        <form className="workflow" onSubmit={submit}>
          <fieldset
            disabled={locked || !limits || system.data?.model.status !== 'ready' || send.isSuccess}
          >
            <div
              className="drop-zone"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault()
                add(event.dataTransfer.files)
              }}
            >
              <TextField
                label="검사 이미지 선택"
                type="file"
                accept="image/jpeg,image/png,.jpg,.jpeg,.png"
                multiple
                onChange={(event) => {
                  if (event.target.files?.length) add(event.target.files)
                  event.target.value = ''
                }}
              />
              <small>파일을 이곳에 끌어다 놓을 수 있습니다.</small>
            </div>
            <div className="form-grid">
              <SelectField label="제품" name="product" required defaultValue="">
                <option value="" disabled>
                  제품 선택
                </option>
                {products.data?.map((item) => (
                  <option key={item.id} value={item.code}>
                    {item.name} ({item.code})
                  </option>
                ))}
              </SelectField>
              <SelectField label="공정" name="process" required defaultValue="">
                <option value="" disabled>
                  공정 선택
                </option>
                {processes.data?.map((item) => (
                  <option key={item.id} value={item.code}>
                    {item.name} ({item.code})
                  </option>
                ))}
              </SelectField>
              <TextField
                label="검사 일시 (브라우저 현지 시각)"
                name="time"
                type="datetime-local"
                required
              />
            </div>
            {(!products.data?.length || !processes.data?.length) && (
              <p>
                <Link to="/settings">설정에서 활성 제품·공정 등록</Link>
              </p>
            )}
            {files.length > 0 && (
              <ol className="file-list">
                {files.map(({ file, id, source }, index) => (
                  <li key={id}>
                    <Preview file={file} />
                    <span>
                      {index + 1}. {file.name}
                    </span>
                    <TextField
                      label={`항목 ${index + 1} 출처 식별자 (선택)`}
                      maxLength={128}
                      value={source}
                      onChange={(event) =>
                        setFiles(
                          files.map((item) =>
                            item.id === id ? { ...item, source: event.target.value } : item,
                          ),
                        )
                      }
                    />
                    <Button
                      onClick={() => {
                        setFiles(files.filter((item) => item.id !== id))
                        setValidation('')
                      }}
                    >
                      제거
                    </Button>
                  </li>
                ))}
              </ol>
            )}
            <Button
              primary
              type="submit"
              disabled={
                !files.length || !products.data?.length || !processes.data?.length || send.isSuccess
              }
            >
              {sending ? '제출 중' : '검사 제출'}
            </Button>
          </fieldset>
          {validation && (
            <p role="alert" className="field-error">
              {validation}
            </p>
          )}
          {send.error && <ErrorState error={send.error} />}
          {waiting && (
            <p role="status">서버가 지정한 대기 시간이 지나면 같은 입력으로 다시 제출할 수 있습니다.</p>
          )}
        </form>
      </SectionCard>
      <SectionCard title="제출 상태 조회">
        <form
          className="lookup-form"
          onSubmit={lookup.handleSubmit(({ id }) => setSearch({ submission: id }))}
        >
          <TextField
            label="제출 ID"
            {...lookup.register('id')}
            error={lookup.formState.errors.id?.message}
            placeholder={isSubmissionId(id) ? id : undefined}
          />
          <Button type="submit">상태 조회</Button>
        </form>
        {isSubmissionId(latest) && latest !== id && (
          <Link to={`?submission=${latest}`}>최근 제출 확인</Link>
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
            {submission.state === 'interrupted' && (
              <p>저장된 결과를 확인한 뒤 미처리 항목을 별도로 제출하세요.</p>
            )}
            <ol className="submission-items">
              {submission.items.map((item) => (
                <li key={item.index}>
                  항목 {item.index + 1} {send.data?.data.id === id && files[item.index]?.file.name} ·{' '}
                  {item.inspection_id ? (
                    <Link to={`/results/${item.inspection_id}`}>검사 상세</Link>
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
            {submission.state !== 'running' && (
              <Button
                onClick={() => {
                  clearSubmission(id)
                  setSearch({})
                  setFiles([])
                  send.reset()
                  retry.current = { fingerprint: '', key: '' }
                }}
              >
                조회 종료
              </Button>
            )}
          </div>
        )}
      </SectionCard>
    </>
  )
}
