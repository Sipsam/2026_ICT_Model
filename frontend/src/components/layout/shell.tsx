import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  AlertCircle,
  BarChart3,
  Boxes,
  CheckCircle2,
  CircleHelp,
  CircuitBoard,
  ClipboardCheck,
  Database,
  FileInput,
  FileSearch,
  LayoutDashboard,
  Menu,
  Settings,
  Tag,
  X,
} from 'lucide-react'
import * as Dialog from '@radix-ui/react-dialog'
import { Suspense, useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router'
import { roles, useAccount, permits, usePermission } from '../../lib/auth'
import { LogoutButton } from '../../features/auth-pages'
import { systemQuery } from '../../lib/query'
import { useLatestSubmission, useSubmission } from '../../lib/submission'
import { LoadingState } from '../common/presentation'
import { Button } from '../ui/primitives'

export const navigation = [
  ['/', '대시보드', LayoutDashboard],
  ['/inspection-management', '검사 관리', ClipboardCheck],
  ['/data-import', '데이터 입력', FileInput],
  ['/results', '검사 결과', FileSearch],
  ['/defect-types', '불량 유형 관리', Tag],
  ['/data-management', '데이터 관리', Database],
  ['/model-management', '모델 관리', Boxes],
  ['/analytics', '통계 분석', BarChart3],
  ['/settings', '설정', Settings],
] as const

function SystemStatus() {
  const status = useQuery(systemQuery)
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 5000)
    return () => window.clearInterval(timer)
  }, [])
  const data = status.data
  const current = data && !status.isError && now - status.dataUpdatedAt < 60_000
  const connection = status.isError ? '연결 실패' : current ? '연결됨' : data ? '확인 필요' : '확인 중'
  const entries = [
    {
      name: '서버',
      label: connection,
      icon: status.isError ? AlertCircle : current ? CheckCircle2 : CircleHelp,
    },
    {
      name: '데이터베이스',
      label: current && data.database.status === 'ready' ? '준비' : '확인 필요',
      icon: current && data.database.status === 'ready' ? CheckCircle2 : CircleHelp,
    },
    {
      name: '이미지 저장소',
      label: current && data.storage.status === 'ready' ? '준비' : '확인 필요',
      icon: current && data.storage.status === 'ready' ? CheckCircle2 : CircleHelp,
    },
    {
      name: 'AI 모델',
      label: current ? (data.model.status === 'ready' ? '준비' : '준비 안 됨') : '확인 필요',
      icon: current ? (data.model.status === 'ready' ? CheckCircle2 : AlertCircle) : CircleHelp,
    },
  ]
  return (
    <section className="system-status" aria-label="시스템 상태">
      <h2>
        <Activity size={15} aria-hidden="true" /> 시스템 상태
      </h2>
      <dl>
        {entries.map(({ name, label, icon: Icon }) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>
              <Icon size={13} aria-hidden="true" />
              {label}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const { data: account } = useAccount()
  const role = account?.role
  const restricted = account?.password_reset_required
  return (
    <>
      <Link to="/" className="brand" onClick={onNavigate}>
        <CircuitBoard size={26} aria-hidden="true" />
        <span>
          <strong>AI VISION</strong>
          <small>품질검사 시스템</small>
        </span>
      </Link>
      <nav aria-label="주 메뉴">
        {!restricted &&
          navigation
            .filter(([path]) => {
              if (path === '/inspection-management') return permits(role, 'submit')
              if (path === '/data-import') return permits(role, 'import')
              return true
            })
            .map(([path, label, Icon]) => (
              <NavLink end={path === '/'} to={path} key={path} onClick={onNavigate}>
                <Icon size={17} aria-hidden="true" />
                {label}
              </NavLink>
            ))}
      </nav>
      {!restricted && role === 'admin' && (
        <nav aria-label="관리자 메뉴">
          <NavLink to="/admin/users" onClick={onNavigate}>
            사용자 관리
          </NavLink>
          <NavLink to="/admin/audit-logs" onClick={onNavigate}>
            감사 로그
          </NavLink>
        </nav>
      )}
      <section className="system-status" aria-label="계정 메뉴">
        <p>
          {account?.display_name} · {role ? roles[role] : '—'}
        </p>
        <div className="actions">
          <NavLink to="/profile" onClick={onNavigate}>
            내 계정
          </NavLink>
          <LogoutButton />
        </div>
      </section>
      {!restricted && <SystemStatus />}
    </>
  )
}

function SubmissionTracker() {
  useSubmission(useLatestSubmission())
  return null
}

export function Shell() {
  const tracksSubmissions = usePermission('submit')
  const { data: account } = useAccount()
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  useEffect(() => {
    document.getElementById('main-content')?.focus()
  }, [pathname])
  useEffect(() => {
    const media = window.matchMedia('(min-width: 1024px)')
    const closeAtDesktop = () => {
      if (media.matches) setOpen(false)
    }
    media.addEventListener('change', closeAtDesktop)
    return () => media.removeEventListener('change', closeAtDesktop)
  }, [])

  return (
    <div className="shell">
      {tracksSubmissions && !account?.password_reset_required && <SubmissionTracker />}
      <a className="skip-link" href="#main-content">
        본문으로 건너뛰기
      </a>
      <aside className="sidebar">
        <Sidebar />
      </aside>
      <div className="mobile-header">
        <Dialog.Root open={open} onOpenChange={setOpen}>
          <Dialog.Trigger asChild>
            <Button>
              <Menu size={18} aria-hidden="true" /> 메뉴
            </Button>
          </Dialog.Trigger>
          <Dialog.Portal>
            <Dialog.Overlay className="drawer-overlay" />
            <Dialog.Content className="drawer" aria-describedby={undefined}>
              <Dialog.Title className="sr-only">품질검사 시스템 메뉴</Dialog.Title>
              <Dialog.Close asChild>
                <Button className="drawer-close" aria-label="메뉴 닫기">
                  <X size={18} />
                </Button>
              </Dialog.Close>
              {open && <Sidebar onNavigate={() => setOpen(false)} />}
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
        <span>ICT 품질검사 시스템</span>
      </div>
      <main id="main-content" tabIndex={-1}>
        <Suspense fallback={<LoadingState label="페이지 불러오는 중" />}>
          <Outlet />
        </Suspense>
      </main>
    </div>
  )
}
