import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'
import { useState, type FormEvent } from 'react'
import { TextField, SelectField } from '../components/common/fields'
import { ErrorState, formatTime, PageHeader, SectionCard } from '../components/common/presentation'
import { DataTable } from '../components/tables/data-table'
import { Button } from '../components/ui/primitives'
import { api, ApiError, responseData, type Schema } from '../lib/api'
import { roles, statuses, useAccount, type Role } from '../lib/auth'

type Account = Schema['PublicAccount']
type AuditEvent = Schema['AuditEvent']
const actions = {
  reject: '가입 거절',
  disable: '계정 비활성화',
  enable: '계정 활성화',
  'revoke-sessions': '세션 폐기',
} as const
type Action = keyof typeof actions | 'approve' | 'role' | 'reset-password'

const labels = {
  ...actions,
  approve: '가입 승인',
  role: '역할 변경',
  'reset-password': '임시 비밀번호 설정',
}

function usePages() {
  const [pages, setPages] = useState<string[]>([])
  return {
    cursor: pages.at(-1),
    reset: () => setPages([]),
    pagination: (next?: string | null) => ({
      previous: pages.length ? () => setPages((current) => current.slice(0, -1)) : undefined,
      next: next ? () => setPages((current) => [...current, next]) : undefined,
    }),
  }
}

function UserActions({ account, own }: { account: Account; own: boolean }) {
  const client = useQueryClient()
  const [role, setRole] = useState<Role>(account.role ?? 'viewer')
  const [resetting, setResetting] = useState(false)
  const change = useMutation({
    mutationFn: async ({ action, password }: { action: Action; password?: string }) => {
      const params = { path: { id: account.id } }
      switch (action) {
        case 'approve':
          return responseData(
            await api.POST('/api/v1/admin/users/{id}/approve', { params, body: { role } }),
          )
        case 'role':
          return responseData(await api.PATCH('/api/v1/admin/users/{id}', { params, body: { role } }))
        case 'reset-password':
          return responseData(
            await api.POST('/api/v1/admin/users/{id}/reset-password', {
              params,
              body: { temporary_password: password ?? '' },
            }),
          )
        default:
          return responseData(await api.POST(`/api/v1/admin/users/{id}/${action}`, { params }))
      }
    },
    onSuccess: async () => {
      setResetting(false)
      await Promise.all([
        client.invalidateQueries({ queryKey: ['admin-users'] }),
        client.invalidateQueries({ queryKey: ['admin-audit'] }),
        client.invalidateQueries({ queryKey: ['auth', 'me'] }),
      ])
    },
    gcTime: 0,
  })
  const [resetError, setResetError] = useState('')

  function apply(action: Action) {
    if (window.confirm(`${account.username} 계정의 ${labels[action]} 작업을 진행하시겠습니까?`))
      change.mutate({ action })
  }

  async function reset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const password = String(new FormData(form).get('temporary_password'))
    if ([...password].length < 15 || [...password].length > 128 || !password.trim()) {
      setResetError('임시 비밀번호는 15~128자로 입력하세요.')
      return
    }
    if (
      !window.confirm(
        `${account.username} 계정의 기존 세션을 종료하고 임시 비밀번호를 설정하시겠습니까?`,
      )
    )
      return
    form.reset()
    setResetError('')
    try {
      await change.mutateAsync({ action: 'reset-password', password })
    } catch {
      setResetError('임시 비밀번호를 설정하지 못했습니다.')
    } finally {
      change.reset()
    }
  }

  const active = account.status === 'active'
  const pending = account.status === 'pending'
  if (account.status === 'rejected') return '—'
  return (
    <fieldset className="admin-actions" disabled={change.isPending}>
      {(pending || active) && (
        <SelectField
          label={`${account.username} 역할`}
          value={role}
          onChange={(event) => setRole(event.target.value as Role)}
        >
          {Object.entries(roles).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </SelectField>
      )}
      <div className="actions">
        {pending && (
          <>
            <Button onClick={() => apply('approve')}>가입 승인</Button>
            <Button onClick={() => apply('reject')}>가입 거절</Button>
          </>
        )}
        {active && (
          <>
            <Button onClick={() => apply('role')} disabled={role === account.role}>
              역할 변경
            </Button>
            <Button onClick={() => apply('disable')}>계정 비활성화</Button>
            <Button onClick={() => apply('revoke-sessions')}>세션 폐기</Button>
            {!own && (
              <Button
                onClick={() => {
                  setResetting(!resetting)
                  setResetError('')
                }}
              >
                비밀번호 재설정
              </Button>
            )}
          </>
        )}
        {account.status === 'disabled' && <Button onClick={() => apply('enable')}>계정 활성화</Button>}
      </div>
      {resetting && (
        <form className="workflow" onSubmit={(event) => void reset(event)}>
          <p>임시 비밀번호는 확인한 계정 소유자에게만 전달하세요. 사용자는 로그인 후 변경해야 합니다.</p>
          <TextField
            label="임시 비밀번호"
            name="temporary_password"
            type="password"
            autoComplete="new-password"
            maxLength={256}
            required
          />
          <Button type="submit">임시 비밀번호 설정</Button>
        </form>
      )}
      {resetError && (
        <p role="alert" className="field-error">
          {resetError}
        </p>
      )}
      {change.error &&
        (change.error instanceof ApiError && change.error.code === 'last_administrator' ? (
          <p role="alert" className="field-error">
            마지막 활성 관리자의 계정 또는 역할을 변경할 수 없습니다.
          </p>
        ) : (
          <ErrorState error={change.error} />
        ))}
    </fieldset>
  )
}

export function UsersPage() {
  const { data: current } = useAccount()
  const { cursor, reset, pagination } = usePages()
  const [filters, setFilters] = useState<{ status?: Account['status']; search?: string }>({
    status: 'pending',
  })
  const users = useQuery({
    queryKey: ['admin-users', filters, cursor],
    queryFn: async ({ signal }) =>
      responseData(
        await api.GET('/api/v1/admin/users', {
          params: { query: { ...filters, cursor, limit: 20 } },
          signal,
        }),
      ),
  })
  function filter(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setFilters({
      status: (form.get('status') || undefined) as Account['status'] | undefined,
      search: String(form.get('search')).trim() || undefined,
    })
    reset()
  }
  const columns: ColumnDef<Account>[] = [
    { accessorKey: 'username', header: '사용자 이름' },
    { accessorKey: 'display_name', header: '표시 이름' },
    { header: '상태', cell: ({ row }) => statuses[row.original.status] },
    { header: '역할', cell: ({ row }) => (row.original.role ? roles[row.original.role] : '—') },
    { header: '등록일', cell: ({ row }) => formatTime(row.original.created_at) },
    {
      header: '관리',
      cell: ({ row }) => (
        <UserActions
          key={`${row.original.id}:${row.original.status}:${row.original.role}`}
          account={row.original}
          own={row.original.id === current?.id}
        />
      ),
    },
  ]
  return (
    <>
      <PageHeader title="사용자 관리" />
      <SectionCard title="계정 검색">
        <form className="filter-grid" onSubmit={filter}>
          <TextField label="사용자 이름 또는 표시 이름" name="search" maxLength={128} />
          <SelectField label="계정 상태" name="status" defaultValue="pending">
            <option value="">전체</option>
            {Object.entries(statuses).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </SelectField>
          <Button type="submit">검색</Button>
        </form>
      </SectionCard>
      <SectionCard title="사용자 계정">
        <DataTable
          rows={users.data?.items ?? []}
          columns={columns}
          getRowId={(row) => row.id}
          label="사용자 계정"
          empty="검색 조건에 해당하는 계정이 없습니다."
          loading={users.isPending}
          error={users.error}
          retry={() => void users.refetch()}
          pagination={pagination(users.data?.next_cursor)}
        />
      </SectionCard>
    </>
  )
}

const auditLabels: Record<string, string> = {
  bootstrap: '최초 관리자 생성',
  register: '가입 신청',
  login: '로그인',
  logout: '로그아웃',
  approve: '가입 승인',
  reject: '가입 거절',
  enable: '계정 활성화',
  disable: '계정 비활성화',
  role_change: '역할 변경',
  revoke_sessions: '세션 폐기',
  password_change: '비밀번호 변경',
  password_reset: '비밀번호 재설정',
  create: '기준정보 등록',
  update: '기준정보 수정',
  submit: '검사 제출',
  inspect: '이미지 검사',
  upload: '가져오기 업로드',
  commit: '가져오기 확정',
  review: '최종판정 등록',
  review_revision: '최종판정 수정',
  export: '내보내기',
}
const auditColumns: ColumnDef<AuditEvent>[] = [
  { header: '시각', cell: ({ row }) => formatTime(row.original.created_at) },
  {
    header: '담당자',
    cell: ({ row: { original: entry } }) =>
      entry.actor_user_id ? (
        <>
          {entry.actor_id}
          <br />
          <small>{entry.actor_user_id}</small>
        </>
      ) : entry.outcome === null ? (
        `${entry.actor_id} (과거 표시 이름)`
      ) : (
        '시스템 / 미인증'
      ),
  },
  {
    header: '역할',
    cell: ({ row }) => (row.original.actor_role ? roles[row.original.actor_role] : '—'),
  },
  { header: '이벤트', cell: ({ row }) => auditLabels[row.original.action] ?? row.original.action },
  {
    header: '대상',
    cell: ({ row: { original: entry } }) => (
      <>
        {entry.entity_kind}
        <br />
        <small>{entry.entity_id}</small>
      </>
    ),
  },
  {
    header: '결과',
    cell: ({ row }) =>
      ({ success: '성공', failed: '실패', denied: '거절' })[row.original.outcome ?? ''] ?? '과거 이력',
  },
  {
    header: '상세',
    cell: ({ row }) =>
      Object.entries(row.original.details)
        .map(([key, value]) => `${key}=${value}`)
        .join(' · ') || '—',
  },
]

export function AuditPage() {
  const { cursor, reset, pagination } = usePages()
  const [filters, setFilters] = useState<{
    since?: string
    until?: string
    actor?: string
    action?: string
  }>({})
  const audit = useQuery({
    queryKey: ['admin-audit', filters, cursor],
    queryFn: async ({ signal }) =>
      responseData(
        await api.GET('/api/v1/admin/audit-logs', {
          params: { query: { ...filters, cursor, limit: 25 } },
          signal,
        }),
      ),
  })
  function filter(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const date = (key: string) => {
      const value = String(form.get(key))
      return value ? new Date(value).toISOString() : undefined
    }
    setFilters({
      since: date('since'),
      until: date('until'),
      actor: String(form.get('actor')).trim() || undefined,
      action: String(form.get('action')) || undefined,
    })
    reset()
  }
  return (
    <>
      <PageHeader title="감사 로그" />
      <SectionCard title="감사 이력 검색">
        <form className="filter-grid" onSubmit={filter}>
          <TextField label="시작 (브라우저 시간대)" name="since" type="datetime-local" />
          <TextField label="종료 (미포함)" name="until" type="datetime-local" />
          <TextField label="담당자 계정 ID" name="actor" maxLength={36} pattern="[0-9a-fA-F\-]{36}" />
          <SelectField label="이벤트 유형" name="action">
            <option value="">전체</option>
            {Object.entries(auditLabels).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </SelectField>
          <Button type="submit">검색</Button>
        </form>
      </SectionCard>
      <SectionCard title="감사 이력">
        <DataTable
          rows={audit.data?.items ?? []}
          columns={auditColumns}
          getRowId={(row) => row.id}
          label="감사 이력"
          empty="검색 조건에 해당하는 이력이 없습니다."
          loading={audit.isPending}
          error={audit.error}
          retry={() => void audit.refetch()}
          pagination={pagination(audit.data?.next_cursor)}
        />
      </SectionCard>
    </>
  )
}
