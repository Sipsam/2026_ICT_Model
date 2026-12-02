import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { TextField } from '../components/common/fields'
import {
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  SectionCard,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { api, mebibytes, responseData, type Schema } from '../lib/api'
import { usePermission } from '../lib/auth'
import { catalogCode } from '../lib/forms'
import { catalogQuery, keys, refreshInspectionReads, systemQuery } from '../lib/query'

type Kind = 'products' | 'processes'
type CatalogAction = { create: Schema['MetadataInput'] } | { id: string; patch: Schema['MetadataPatch'] }

function CatalogList({ kind, title }: { kind: Kind; title: string }) {
  const editable = usePermission('admin')
  const query = useQuery(catalogQuery(kind, false))
  const client = useQueryClient()
  const [editing, setEditing] = useState<Schema['Metadata'] | 'new'>()
  const [validation, setValidation] = useState('')
  const path = kind === 'products' ? '/api/v1/products' : '/api/v1/processes'
  const detailPath = kind === 'products' ? '/api/v1/products/{id}' : '/api/v1/processes/{id}'
  const change = useMutation({
    mutationFn: async (action: CatalogAction) =>
      'create' in action
        ? responseData(await api.POST(path, { body: action.create }))
        : responseData(
            await api.PATCH(detailPath, { params: { path: { id: action.id } }, body: action.patch }),
          ),
    onSuccess: async () => {
      setEditing(undefined)
      await Promise.all([
        client.invalidateQueries({ queryKey: keys.catalog(kind) }),
        client.invalidateQueries({ queryKey: ['inspection'] }),
        refreshInspectionReads(client),
      ])
    },
  })
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!editing || change.isPending) return
    const form = new FormData(event.currentTarget)
    const name = String(form.get('name')).trim()
    if (!name) return setValidation('이름을 입력하세요.')
    if (editing === 'new') {
      const code = catalogCode.safeParse(form.get('code'))
      if (!code.success) return setValidation(code.error.issues[0]?.message ?? '코드를 확인하세요.')
      change.mutate({ create: { name, code: code.data } })
    } else {
      const active = form.has('active')
      if (
        active !== editing.active &&
        !window.confirm(
          active ? '이 항목을 다시 활성화하시겠습니까?' : '이 항목을 비활성화하시겠습니까?',
        )
      )
        return
      change.mutate({ id: editing.id, patch: { name, active } })
    }
  }
  return (
    <SectionCard
      title={title}
      action={
        editable && (
          <Button
            onClick={() => {
              setEditing('new')
              setValidation('')
              change.reset()
            }}
            disabled={change.isPending}
          >
            {title} 등록
          </Button>
        )
      }
    >
      {query.isPending && <LoadingState />}
      {query.error && <ErrorState error={query.error} retry={() => void query.refetch()} />}
      {query.data &&
        (query.data.length ? (
          <ul className="taxonomy-list">
            {query.data.map((item) => (
              <li key={item.id} className="catalog-row">
                <div>
                  <strong>{item.name}</strong>{' '}
                  <small>
                    {item.code} · {item.active ? '활성' : '비활성'}
                  </small>
                </div>
                {editable && (
                  <Button
                    aria-label={`${item.name} 수정`}
                    disabled={change.isPending}
                    onClick={() => {
                      setEditing(item)
                      setValidation('')
                      change.reset()
                    }}
                  >
                    수정
                  </Button>
                )}
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState message="등록된 항목이 없습니다." />
        ))}
      {editable && editing && (
        <form key={editing === 'new' ? 'new' : editing.id} className="workflow" onSubmit={submit}>
          <fieldset disabled={change.isPending}>
            <TextField
              label={`${title} 코드`}
              name="code"
              required
              maxLength={64}
              defaultValue={editing === 'new' ? '' : editing.code}
              readOnly={editing !== 'new'}
            />
            <TextField
              label={`${title} 이름`}
              name="name"
              maxLength={128}
              required
              defaultValue={editing === 'new' ? '' : editing.name}
            />
            {editing !== 'new' && (
              <label>
                <input type="checkbox" name="active" defaultChecked={editing.active} /> 활성 항목
              </label>
            )}
            <div className="actions">
              <Button type="submit" primary>
                {change.isPending ? '저장 중' : `${title} 저장`}
              </Button>
              <Button onClick={() => setEditing(undefined)}>취소</Button>
            </div>
          </fieldset>
          {validation && (
            <p role="alert" className="field-error">
              {validation}
            </p>
          )}
          {change.error && <ErrorState error={change.error} />}
        </form>
      )}
      {change.isSuccess && <p role="status">{change.data.name} 저장 완료</p>}
    </SectionCard>
  )
}

export function SettingsPage() {
  const system = useQuery(systemQuery)
  const data = system.data
  return (
    <>
      <PageHeader title="설정" />
      <div className="detail-grid">
        <CatalogList kind="products" title="제품" />
        <CatalogList kind="processes" title="공정" />
        <SectionCard title="애플리케이션 상태">
          {system.isPending && <LoadingState />}
          {system.error && <ErrorState error={system.error} retry={() => void system.refetch()} />}
          {data && (
            <dl className="definition-list">
              <div>
                <dt>시간대</dt>
                <dd>{data.timezone}</dd>
              </div>
              <div>
                <dt>API 버전</dt>
                <dd>{data.app_version}</dd>
              </div>
              <div>
                <dt>데이터베이스</dt>
                <dd>준비됨 · {data.database.revision}</dd>
              </div>
              <div>
                <dt>저장소</dt>
                <dd>준비됨</dd>
              </div>
              <div>
                <dt>모델</dt>
                <dd>
                  {data.model.status === 'ready' ? '준비됨' : '준비 안 됨'} ·{' '}
                  {data.model.bundle_id ?? '—'}
                </dd>
              </div>
              <div>
                <dt>이미지 업로드</dt>
                <dd>
                  {data.limits.max_batch_size}장 · 요청당 {mebibytes(data.limits.max_request_bytes)}
                </dd>
              </div>
              <div>
                <dt>외부 파일</dt>
                <dd>
                  {data.limits.import_rows}행 · {mebibytes(data.limits.import_bytes)}
                </dd>
              </div>
            </dl>
          )}
        </SectionCard>
      </div>
    </>
  )
}
