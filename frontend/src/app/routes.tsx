import { Route, Routes } from 'react-router'
import { lazy, useEffect } from 'react'
import { Shell } from '../components/layout/shell'
import { AuthForm, Forbidden, Gate, PendingApproval, ProfilePage } from '../features/auth-pages'
import { watchSession } from '../lib/auth'

const UsersPage = lazy(() =>
  import('../features/admin-pages').then((mod) => ({ default: mod.UsersPage })),
)
const AuditPage = lazy(() =>
  import('../features/admin-pages').then((mod) => ({ default: mod.AuditPage })),
)

const Dashboard = lazy(() => import('../features/dashboard').then((mod) => ({ default: mod.Dashboard })))
const HistoryPage = lazy(() =>
  import('../features/history').then((mod) => ({ default: mod.HistoryPage })),
)
const InspectionDetail = lazy(() =>
  import('../features/history').then((mod) => ({ default: mod.InspectionDetail })),
)
const SubmissionPage = lazy(() =>
  import('../features/submission-page').then((mod) => ({ default: mod.SubmissionPage })),
)
const AnalyticsPage = lazy(() =>
  import('../features/reference-pages').then((mod) => ({ default: mod.AnalyticsPage })),
)
const DefectTypesPage = lazy(() =>
  import('../features/reference-pages').then((mod) => ({ default: mod.DefectTypesPage })),
)
const ImportPage = lazy(() =>
  import('../features/import-page').then((mod) => ({ default: mod.ImportPage })),
)
const ModelsPage = lazy(() =>
  import('../features/reference-pages').then((mod) => ({ default: mod.ModelsPage })),
)
const NotFound = lazy(() =>
  import('../features/reference-pages').then((mod) => ({ default: mod.NotFound })),
)
const SettingsPage = lazy(() =>
  import('../features/reference-pages').then((mod) => ({ default: mod.SettingsPage })),
)

export function AppRoutes() {
  useEffect(watchSession, [])
  return (
    <Routes>
      <Route path="login" element={<AuthForm key="login" />} />
      <Route path="register" element={<AuthForm key="register" registration />} />
      <Route path="pending-approval" element={<PendingApproval />} />
      <Route path="403" element={<Forbidden />} />
      <Route element={<Gate />}>
        <Route element={<Shell />}>
          <Route index element={<Dashboard />} />
          <Route element={<Gate permission="submit" />}>
            <Route path="inspection-management" element={<SubmissionPage />} />
          </Route>
          <Route element={<Gate permission="import" />}>
            <Route path="data-import" element={<ImportPage />} />
          </Route>
          <Route path="profile" element={<ProfilePage />} />
          <Route element={<Gate permission="admin" />}>
            <Route path="admin/users" element={<UsersPage />} />
            <Route path="admin/audit-logs" element={<AuditPage />} />
          </Route>
          <Route path="results" element={<HistoryPage />} />
          <Route path="results/:inspectionId" element={<InspectionDetail />} />
          <Route path="defect-types" element={<DefectTypesPage />} />
          <Route path="data-management" element={<HistoryPage management />} />
          <Route path="model-management" element={<ModelsPage />} />
          <Route path="analytics" element={<AnalyticsPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Route>
    </Routes>
  )
}
