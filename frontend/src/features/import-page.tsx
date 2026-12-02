import { useMutation, useQuery } from '@tanstack/react-query'
import { useRef, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import { SelectField, TextField } from '../components/common/fields'
import {
  defects,
  ErrorState,
  LoadingState,
  PageHeader,
  SectionCard,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { useImportCommit } from '../hooks/use-inspection-mutations'
import { useRetryWindow } from '../hooks/use-retry-window'
import { api, mebibytes, ApiError, responseData, uploadImport, type Schema } from '../lib/api'
import { systemQuery } from '../lib/query'
import { isSubmissionId } from '../lib/submission'

const fields = {
  product_code: '제품 코드',
  inspected_at: '검사 일시',
  process_code: '검사 공정',
  judgment: '판정',
  defect_type: '불량 유형',
  source_id: '출처 식별자',
} as const
type Field = keyof typeof fields
const keys = Object.keys(fields) as Field[]
const judgmentOptions = { normal: '정상', defective: '불량' }
const defectOptions = { ...defects, unspecified: '유형 미확정·기타 (대표 유형 없음)' }
const errors: Record<string, string> = {
  required: '필수 값이 비어 있습니다.',
  invalid_timestamp: '검사 일시 또는 시간대가 유효하지 않습니다.',
  invalid_value: '값의 형식 또는 매핑을 확인하세요.',
  normal_has_defect_type: '정상 판정에는 불량 유형을 지정할 수 없습니다.',
  explicit_mapping_required: '불량 행에 유형 또는 명시적으로 매핑할 미확정 값을 입력하세요.',
  unknown_catalog_code: '설정에 등록된 제품·공정 코드를 사용하세요.',
  source_conflict: '같은 출처 식별자에 다른 검사 값이 있습니다.',
  no_data_rows: '시트에 데이터 행이 없습니다.',
}

function Records({
  label,
  columns,
  rows,
}: {
  label: string
  columns: string[]
  rows: (string | null)[][]
}) {
  return (
    <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
      <table>
        <caption className="sr-only">{label}</caption>
        <thead>
          <tr>
            {columns.map((name, index) => (
              <th key={index} scope="col">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {row.map((value, col) => (
                <td key={col}>{value ?? '—'}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {!rows.length && <p>표시할 행이 없습니다.</p>}
    </div>
  )
}

type ValueRow = { id: string; raw: string; standard: string }
function ValueMapping({
  label,
  rows,
  options,
  samples,
  change,
}: {
  label: string
  rows: ValueRow[]
  options: Record<string, string>
  samples: string[]
  change: (rows: ValueRow[]) => void
}) {
  const create = (raw = '') => ({ id: crypto.randomUUID(), raw, standard: '' })
  const candidates = samples.filter((value) => !rows.some((row) => row.raw === value))
  return (
    <fieldset className="mapping-values">
      <legend>{label} 값 매핑</legend>
      {rows.map((row, index) => (
        <div key={row.id} className="mapping-row">
          <TextField
            label={`${label} 원본 값 ${index + 1}`}
            value={row.raw}
            required
            maxLength={128}
            onChange={(event) =>
              change(
                rows.map((item) => (item.id === row.id ? { ...item, raw: event.target.value } : item)),
              )
            }
          />
          <SelectField
            label={`${label} 표준 값 ${index + 1}`}
            value={row.standard}
            required
            onChange={(event) =>
              change(
                rows.map((item) =>
                  item.id === row.id ? { ...item, standard: event.target.value } : item,
                ),
              )
            }
          >
            <option value="" disabled>
              선택
            </option>
            {Object.entries(options).map(([key, value]) => (
              <option key={key} value={key}>
                {value}
              </option>
            ))}
          </SelectField>
          <Button
            aria-label={`${label} 매핑 ${index + 1} 제거`}
            onClick={() => change(rows.filter((item) => item.id !== row.id))}
          >
            제거
          </Button>
        </div>
      ))}
      <div className="actions">
        <Button disabled={rows.length >= 100} onClick={() => change([...rows, create()])}>
          {label} 값 추가
        </Button>
        {candidates.length > 0 && (
          <Button
            disabled={rows.length >= 100}
            onClick={() => change([...rows, ...candidates.slice(0, 100 - rows.length).map(create)])}
          >
            표본의 {label} 값 추가
          </Button>
        )}
      </div>
    </fieldset>
  )
}

function ImportPlan({ job, defaultTimezone }: { job: Schema['ImportJob']; defaultTimezone: string }) {
  const [sheetName, setSheetName] = useState(job.sheets[0]?.name ?? '')
  const sheet = job.sheets.find((item) => item.name === sheetName)
  const [columns, setColumns] = useState<Partial<Record<Field, number>>>({})
  const [judgments, setJudgments] = useState<ValueRow[]>([])
  const [types, setTypes] = useState<ValueRow[]>([])
  const [validation, setValidation] = useState('')
  const [confirm, setConfirm] = useState(false)
  const preview = useMutation({
    mutationFn: (body: Schema['ImportMapping']) =>
      api
        .POST('/api/v1/imports/{id}/preview', { params: { path: { id: job.id } }, body })
        .then(responseData),
  })
  const commit = useImportCommit(job.id)
  const saved = commit.data ?? job.result
  const waiting = useRetryWindow(preview.error ?? commit.error)
  const busy = preview.isPending || commit.isPending || waiting
  const plan = preview.data

  function changed() {
    preview.reset()
    commit.reset()
    setValidation('')
    setConfirm(false)
  }
  function samples(field: 'judgment' | 'defect_type') {
    const index = columns[field]
    return index === undefined
      ? []
      : [
          ...new Set(
            sheet?.sample_rows
              .map((row) => row[index]?.trim().normalize('NFC'))
              .filter((value): value is string => !!value),
          ),
        ]
  }
  function validate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = new FormData(event.currentTarget)
    changed()
    if (!sheet || keys.slice(0, 5).some((field) => columns[field] === undefined))
      return setValidation('필수 공통 항목마다 원본 열을 선택하세요.')
    const selected = Object.values(columns)
    if (new Set(selected).size !== selected.length)
      return setValidation('항목마다 서로 다른 원본 열을 선택하세요.')
    const values = (rows: ValueRow[]) =>
      rows.map(({ raw, standard }) => [raw.trim().normalize('NFC'), standard] as const)
    const j = values(judgments)
    const d = values(types)
    if (
      [j, d].some(
        (group) =>
          group.some(([raw]) => !raw) || new Set(group.map(([raw]) => raw)).size !== group.length,
      )
    )
      return setValidation('각 목록의 원본 값은 비어 있거나 중복될 수 없습니다.')
    preview.mutate({
      sheet: sheet.name,
      columns: columns as Schema['ColumnMapping'],
      judgment_values: Object.fromEntries(j) as Schema['ImportMapping']['judgment_values'],
      defect_values: Object.fromEntries(
        d.map(([raw, value]) => [raw, value === 'unspecified' ? null : value]),
      ) as Schema['ImportMapping']['defect_values'],
      source_namespace: String(form.get('namespace')).trim(),
      timezone: String(form.get('timezone')).trim(),
    })
  }
  if (saved)
    return (
      <SectionCard title="가져오기 결과">
        <p role="status">
          저장 {saved.imported_count}건 · 동일 중복 건너뜀 {saved.duplicate_count}건
        </p>
        <Link to="/data-management?source_kind=spreadsheet">외부 가져오기 검사 이력</Link>
        <p className="scope-note">이력에서 가져온 행의 검사 일시를 포함하는 기간을 선택하세요.</p>
      </SectionCard>
    )
  if (!sheet)
    return (
      <SectionCard title="원본 미리보기">
        <p>사용할 수 있는 시트가 없습니다.</p>
      </SectionCard>
    )

  return (
    <>
      <SectionCard title="원본 미리보기">
        <SelectField
          label="시트"
          value={sheet.name}
          disabled={busy}
          onChange={(event) => {
            setSheetName(event.target.value)
            setColumns({})
            setJudgments([])
            setTypes([])
            changed()
          }}
        >
          {job.sheets.map((item) => (
            <option key={item.name}>{item.name}</option>
          ))}
        </SelectField>
        <Records label="원본 표본" columns={sheet.columns} rows={sheet.sample_rows} />
      </SectionCard>
      <SectionCard title="공통 항목 및 값 매핑">
        <form className="workflow" onSubmit={validate} onChange={changed}>
          <fieldset disabled={busy}>
            <div className="form-grid">
              <TextField label="출처 이름 (중복 확인 기준)" name="namespace" required maxLength={128} />
              <TextField
                label="타임스탬프 시간대 (IANA)"
                name="timezone"
                defaultValue={defaultTimezone}
                required
                maxLength={128}
              />
              {keys.map((field) => (
                <SelectField
                  key={field}
                  label={`${fields[field]} (${field === 'source_id' ? '선택' : '필수'})`}
                  value={columns[field] ?? ''}
                  onChange={(event) => {
                    const selection = event.target.value
                    if (!selection) {
                      const next = { ...columns }
                      delete next[field]
                      setColumns(next)
                    } else setColumns({ ...columns, [field]: Number(selection) })
                  }}
                >
                  <option value="">미지정</option>
                  {sheet.columns.map((name, index) => (
                    <option key={index} value={index}>
                      {index + 1}. {name}
                    </option>
                  ))}
                </SelectField>
              ))}
            </div>
            <p>
              시간대가 없는 일시는 지정한 시간대로 해석합니다. 유형 미확정·기타는 원본 값을 명시적으로
              연결하세요.
            </p>
            <ValueMapping
              label="판정"
              rows={judgments}
              options={judgmentOptions}
              samples={samples('judgment')}
              change={(rows) => {
                setJudgments(rows)
                changed()
              }}
            />
            <ValueMapping
              label="불량 유형"
              rows={types}
              options={defectOptions}
              samples={samples('defect_type')}
              change={(rows) => {
                setTypes(rows)
                changed()
              }}
            />
            <Button primary type="submit">
              {preview.isPending ? '검증 중' : '매핑 검증'}
            </Button>
          </fieldset>
        </form>
        {validation && (
          <p role="alert" className="field-error">
            {validation}
          </p>
        )}
        {preview.error && <ErrorState error={preview.error} />}
        {waiting && <p role="status">서버가 지정한 대기 시간이 지나면 다시 시도할 수 있습니다.</p>}
      </SectionCard>
      {plan && (
        <SectionCard title="검증 및 확정">
          <p role="status">
            원본 {plan.row_count}행 · 유효 신규 {plan.valid_count}행 · 오류 {plan.error_count}행 · 동일
            중복 {plan.duplicate_count}행 · 확정 가능 {plan.plan_id ? plan.valid_count : 0}행
          </p>
          {plan.errors.length > 0 && (
            <>
              <p>
                아래는 서버가 반환한 오류입니다. 충돌 행{' '}
                {
                  new Set(
                    plan.errors
                      .filter((error) => error.code === 'source_conflict')
                      .map((error) => error.row_number),
                  ).size
                }
                개가 이 목록에 있습니다.
              </p>
              <Records
                label="행별 검증 오류"
                columns={['원본 행', '항목', '오류']}
                rows={plan.errors.map((error) => [
                  String(error.row_number),
                  fields[error.field as Field] ?? error.field,
                  errors[error.code] ?? error.code,
                ])}
              />
            </>
          )}
          <Records
            label="매핑된 표본"
            columns={keys.map((field) => fields[field])}
            rows={plan.sample_rows.map((row) => keys.map((field) => row[field] ?? null))}
          />
          {!plan.plan_id && (
            <p>오류를 수정한 후 다시 검증하세요. 원본을 수정했다면 새 파일을 업로드하세요.</p>
          )}
          {commit.error && <ErrorState error={commit.error} />}
          {commit.error instanceof ApiError && commit.error.code === 'plan_conflict' && (
            <p role="alert">검증 계획이 만료되었거나 변경되었습니다. 다시 검증한 뒤 확정하세요.</p>
          )}
          {plan.plan_id && (
            <div className="actions">
              <label>
                <input
                  type="checkbox"
                  checked={confirm}
                  disabled={busy}
                  onChange={(event) => setConfirm(event.target.checked)}
                />{' '}
                검증된 계획의 신규 행을 저장하고 동일 중복을 건너뜁니다.
              </label>
              <Button
                primary
                disabled={
                  !confirm ||
                  busy ||
                  (commit.error instanceof ApiError && commit.error.code === 'plan_conflict')
                }
                onClick={() => {
                  if (plan.plan_id)
                    commit.mutate({ plan_id: plan.plan_id, duplicate_policy: 'skip_identical' })
                }}
              >
                {commit.isPending ? '저장 중' : '가져오기 확정'}
              </Button>
            </div>
          )}
        </SectionCard>
      )}
    </>
  )
}

export function ImportPage() {
  const [search, setSearch] = useSearchParams()
  const id = search.get('job') ?? ''
  const [file, setFile] = useState<File>()
  const [validation, setValidation] = useState('')
  const key = useRef('')
  const system = useQuery(systemQuery)
  const job = useQuery({
    queryKey: ['import', id],
    enabled: isSubmissionId(id),
    queryFn: ({ signal }) =>
      api.GET('/api/v1/imports/{id}', { params: { path: { id } }, signal }).then(responseData),
  })
  const upload = useMutation({
    mutationFn: ({ file, key }: { file: File; key: string }) => uploadImport(file, key),
  })
  const waiting = useRetryWindow(upload.error)
  return (
    <>
      <PageHeader title="데이터 입력" />
      <SectionCard title="CSV / Excel 가져오기">
        <p>
          UTF-8 CSV (BOM 지원) 또는 XLSX · 첫 행은 열 이름입니다.{' '}
          {system.data &&
            `최대 ${system.data.limits.import_rows?.toLocaleString()}행, ${system.data.limits.import_columns}열, ${mebibytes(system.data.limits.import_bytes)}.`}
        </p>
        {system.error && <ErrorState error={system.error} retry={() => void system.refetch()} />}
        <form
          className="lookup-form"
          onSubmit={(event) => {
            event.preventDefault()
            if (!file || waiting || upload.isPending) return
            const limit = system.data?.limits.import_bytes
            if (
              !/\.(csv|xlsx)$/i.test(file.name) ||
              !file.size ||
              (limit !== undefined && file.size > limit)
            )
              return setValidation('CSV 또는 XLSX 파일 형식과 크기를 확인하세요.')
            upload.mutate({ file, key: key.current }, { onSuccess: (job) => setSearch({ job: job.id }) })
          }}
        >
          <TextField
            label="검사 데이터 파일"
            type="file"
            accept=".csv,.xlsx"
            disabled={upload.isPending}
            onChange={(event) => {
              setFile(event.target.files?.[0])
              setValidation('')
              upload.reset()
              key.current = crypto.randomUUID()
            }}
          />
          <Button primary type="submit" disabled={!file || waiting || upload.isPending}>
            {upload.isPending ? '업로드 중' : '파일 업로드'}
          </Button>
        </form>
        {validation && (
          <p role="alert" className="field-error">
            {validation}
          </p>
        )}
        {upload.error && <ErrorState error={upload.error} />}
        {waiting && <p role="status">서버가 지정한 대기 시간이 지나면 다시 업로드할 수 있습니다.</p>}
      </SectionCard>
      {id && !isSubmissionId(id) && <p role="alert">유효한 가져오기 ID가 필요합니다.</p>}
      {isSubmissionId(id) && (job.isPending || system.isPending) && <LoadingState />}
      {job.error && <ErrorState error={job.error} retry={() => void job.refetch()} />}
      {job.data && system.data && (
        <ImportPlan key={job.data.id} job={job.data} defaultTimezone={system.data.timezone} />
      )}
    </>
  )
}
