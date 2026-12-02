import { useState } from 'react'
import { zodResolver } from '@hookform/resolvers/zod'
import { useForm } from 'react-hook-form'
import { Link, Navigate, Outlet, useLocation, useNavigate } from 'react-router'
import { CircuitBoard } from 'lucide-react'
import { z } from 'zod'
import { TextField } from '../components/common/fields'
import {
  ErrorState,
  formatTime,
  LoadingState,
  PageHeader,
  SectionCard,
} from '../components/common/presentation'
import { Button } from '../components/ui/primitives'
import { api, ApiError, responseData } from '../lib/api'
import {
  internalDestination,
  roles,
  setAccount,
  signOut,
  statuses,
  useAccount,
  usePermission,
} from '../lib/auth'

const username = z
  .string()
  .regex(/^[a-zA-Z0-9][a-zA-Z0-9._-]{2,31}$/, '영문, 숫자, 점, 밑줄, 하이픈으로 3~32자를 입력하세요.')
const newPassword = z
  .string()
  .refine(
    (value) => [...value].length >= 15 && [...value].length <= 128 && value.trim(),
    '비밀번호는 15~128자로 입력하세요.',
  )
const loginSchema = z.object({
  username,
  password: z.string().min(1, '비밀번호를 입력하세요.').max(256),
  display_name: z.string().optional(),
  confirmation: z.string().optional(),
})
const registerSchema = loginSchema
  .extend({
    display_name: z.string().trim().min(1, '표시 이름을 입력하세요.').max(128),
    password: newPassword,
  })
  .refine((input) => input.confirmation === input.password, {
    path: ['confirmation'],
    message: '비밀번호가 일치하지 않습니다.',
  })
const passwordSchema = z
  .object({
    current_password: z.string().min(1, '현재 비밀번호를 입력하세요.').max(256),
    new_password: newPassword,
    confirmation: z.string(),
  })
  .refine((input) => input.new_password === input.confirmation, {
    path: ['confirmation'],
    message: '비밀번호가 일치하지 않습니다.',
  })

function message(error: unknown) {
  if (error instanceof ApiError) {
    if (error.status === 429)
      return `요청이 많습니다. ${Math.max(1, Math.ceil((error.retryAfterMs ?? 1000) / 1000))}초 후 다시 시도하세요.`
    const labels: Record<string, string> = {
      invalid_credentials: '사용자 이름 또는 비밀번호를 확인하세요.',
      account_disabled: '계정이 비활성화되었습니다. 관리자에게 문의하세요.',
      account_rejected: '가입 신청이 거절되었습니다. 관리자에게 문의하세요.',
      username_conflict: '이미 사용 중인 사용자 이름입니다.',
      password_verification_failed: '현재 비밀번호를 확인하세요.',
      invalid_password: '새 비밀번호는 현재 비밀번호와 달라야 하며 15~128자여야 합니다.',
      csrf_required: '페이지를 새로고침한 뒤 다시 시도하세요.',
    }
    const label = labels[error.code]
    if (label) return label
  }
  return '요청을 완료하지 못했습니다. 입력값과 연결 상태를 확인하세요.'
}

export function AuthCard({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <main className="auth-layout">
      <section className="auth-card">
        <div className="auth-brand">
          <CircuitBoard size={26} aria-hidden="true" /> AI VISION 품질검사 시스템
        </div>
        <h1>{title}</h1>
        {children}
      </section>
    </main>
  )
}

export function Gate({ permission }: { permission?: 'submit' | 'import' | 'admin' }) {
  const account = useAccount()
  const location = useLocation()
  const permitted = usePermission(permission ?? 'admin')
  if (account.isPending) return <LoadingState label="로그인 상태 확인 중" />
  if (account.isError) return <ErrorState error={account.error} retry={() => void account.refetch()} />
  if (!account.data)
    return (
      <Navigate
        to="/login"
        replace
        state={{ from: location.pathname + location.search + location.hash }}
      />
    )
  if (account.data.password_reset_required && location.pathname !== '/profile')
    return <Navigate to="/profile" replace />
  if (permission && !permitted) return <Navigate to="/403" replace />
  return <Outlet />
}

export function AuthForm({ registration = false }: { registration?: boolean }) {
  const account = useAccount()
  const navigate = useNavigate()
  const location = useLocation()
  const from = internalDestination(location.state?.from)
  const [visible, setVisible] = useState(false)
  const [error, setError] = useState('')
  const {
    register,
    handleSubmit,
    resetField,
    formState: { errors, isSubmitting },
  } = useForm<z.infer<typeof loginSchema>>({
    resolver: zodResolver(registration ? registerSchema : loginSchema),
  })
  if (account.data)
    return <Navigate to={account.data.password_reset_required ? '/profile' : from} replace />

  async function submit(input: z.infer<typeof loginSchema>) {
    setError('')
    try {
      const credentials = { username: input.username, password: input.password }
      if (registration) {
        responseData(
          await api.POST('/api/v1/auth/register', {
            body: { ...credentials, display_name: input.display_name ?? '' },
          }),
        )
        navigate('/pending-approval', { replace: true })
      } else {
        const signedIn = responseData(await api.POST('/api/v1/auth/login', { body: credentials }))
        setAccount(signedIn)
        navigate(signedIn.password_reset_required ? '/profile' : from, { replace: true })
      }
    } catch (failure) {
      if (failure instanceof ApiError && failure.code === 'account_pending')
        navigate('/pending-approval', { replace: true })
      else setError(message(failure))
      resetField('password')
      if (registration) resetField('confirmation')
    }
  }

  return (
    <AuthCard title={registration ? '회원가입' : '로그인'}>
      <p>가입 신청은 관리자 승인 후 사용할 수 있습니다.</p>
      <form className="workflow" onSubmit={handleSubmit(submit)} noValidate>
        <fieldset disabled={isSubmitting}>
          <TextField
            label="사용자 이름"
            autoComplete="username"
            maxLength={32}
            error={errors.username?.message}
            {...register('username')}
          />
          {registration && (
            <TextField
              label="표시 이름"
              autoComplete="name"
              maxLength={128}
              error={errors.display_name?.message}
              {...register('display_name')}
            />
          )}
          <TextField
            label="비밀번호"
            autoComplete={registration ? 'new-password' : 'current-password'}
            type={visible ? 'text' : 'password'}
            maxLength={256}
            error={errors.password?.message}
            {...register('password')}
          />
          <Button aria-pressed={visible} onClick={() => setVisible(!visible)}>
            {visible ? '비밀번호 숨기기' : '비밀번호 표시'}
          </Button>
          {registration && (
            <TextField
              label="비밀번호 확인"
              autoComplete="new-password"
              type={visible ? 'text' : 'password'}
              maxLength={256}
              error={errors.confirmation?.message}
              {...register('confirmation')}
            />
          )}
        </fieldset>
        {error && (
          <p role="alert" className="field-error">
            {error}
          </p>
        )}
        <Button primary type="submit" disabled={isSubmitting}>
          {isSubmitting ? '처리 중' : registration ? '가입 신청' : '로그인'}
        </Button>
      </form>
      <Link to={registration ? '/login' : '/register'}>
        {registration ? '로그인으로 돌아가기' : '회원가입'}
      </Link>
    </AuthCard>
  )
}

export function PendingApproval() {
  return (
    <AuthCard title="승인 대기">
      <p>관리자가 가입 신청을 승인한 뒤 로그인할 수 있습니다.</p>
      <Link to="/login">로그인으로 돌아가기</Link>
    </AuthCard>
  )
}

export function Forbidden() {
  return (
    <AuthCard title="접근 권한 없음 (403)">
      <p>현재 역할로 이 작업을 수행할 수 없습니다.</p>
      <Link to="/">대시보드로 이동</Link>
    </AuthCard>
  )
}

export function LogoutButton() {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const navigate = useNavigate()
  async function logout() {
    setPending(true)
    setError('')
    try {
      await signOut()
      navigate('/login', { replace: true })
    } catch (failure) {
      setError(message(failure))
    } finally {
      setPending(false)
    }
  }
  return (
    <>
      <Button disabled={pending} onClick={() => void logout()}>
        {pending ? '로그아웃 중' : '로그아웃'}
      </Button>
      {error && <p role="alert">{error}</p>}
    </>
  )
}

export function ProfilePage() {
  const { data: account } = useAccount()
  const [error, setError] = useState('')
  const navigate = useNavigate()
  const {
    register,
    handleSubmit,
    reset,
    formState: { errors, isSubmitting },
  } = useForm<z.infer<typeof passwordSchema>>({ resolver: zodResolver(passwordSchema) })
  if (!account) return null
  async function save({ current_password, new_password }: z.infer<typeof passwordSchema>) {
    setError('')
    try {
      await api.POST('/api/v1/auth/change-password', { body: { current_password, new_password } })
      setAccount(null)
      navigate('/login', { replace: true })
    } catch (failure) {
      setError(message(failure))
      reset()
    }
  }
  return (
    <>
      <PageHeader title="내 계정">
        <LogoutButton />
      </PageHeader>
      <SectionCard title="계정 정보">
        <dl className="definition-list">
          <div>
            <dt>사용자 이름</dt>
            <dd>{account.username}</dd>
          </div>
          <div>
            <dt>표시 이름</dt>
            <dd>{account.display_name}</dd>
          </div>
          <div>
            <dt>역할</dt>
            <dd>{account.role ? roles[account.role] : '—'}</dd>
          </div>
          <div>
            <dt>상태</dt>
            <dd>{statuses[account.status]}</dd>
          </div>
          <div>
            <dt>세션 최대 만료</dt>
            <dd>{formatTime(new Date(account.absolute_expiry * 1000).toISOString())}</dd>
          </div>
        </dl>
      </SectionCard>
      <SectionCard title="비밀번호 변경">
        <p>
          {account.password_reset_required
            ? '임시 비밀번호를 변경해야 업무 기능을 이용할 수 있습니다.'
            : '비밀번호 변경 후 모든 세션이 종료됩니다.'}
        </p>
        <form className="workflow" onSubmit={handleSubmit(save)} noValidate>
          <fieldset disabled={isSubmitting}>
            <TextField
              label="현재 비밀번호"
              type="password"
              autoComplete="current-password"
              maxLength={256}
              error={errors.current_password?.message}
              {...register('current_password')}
            />
            <TextField
              label="새 비밀번호"
              type="password"
              autoComplete="new-password"
              maxLength={256}
              error={errors.new_password?.message}
              {...register('new_password')}
            />
            <TextField
              label="새 비밀번호 확인"
              type="password"
              autoComplete="new-password"
              maxLength={256}
              error={errors.confirmation?.message}
              {...register('confirmation')}
            />
          </fieldset>
          {error && (
            <p role="alert" className="field-error">
              {error}
            </p>
          )}
          <Button primary type="submit" disabled={isSubmitting}>
            {isSubmitting ? '변경 중' : '비밀번호 변경'}
          </Button>
        </form>
      </SectionCard>
    </>
  )
}
