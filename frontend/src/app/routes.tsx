import { Route, Routes } from 'react-router'
import { lazy } from 'react'
import { Shell } from '../components/layout/shell'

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
  import('../features/reference-pages').then((mod) => ({ default: mod.ImportPage })),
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
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Dashboard />} />
        <Route path="inspection-management" element={<SubmissionPage />} />
        <Route path="data-import" element={<ImportPage />} />
        <Route path="results" element={<HistoryPage />} />
        <Route path="results/:inspectionId" element={<InspectionDetail />} />
        <Route path="defect-types" element={<DefectTypesPage />} />
        <Route path="data-management" element={<HistoryPage management />} />
        <Route path="model-management" element={<ModelsPage />} />
        <Route path="analytics" element={<AnalyticsPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
