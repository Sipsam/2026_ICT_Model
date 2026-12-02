import type { Schema } from '../src/lib/api'

export const pin = 'a'.repeat(64)
export const id = '11111111-2222-4333-8444-555555555555'
export const metadata = { id, code: 'SYNTHETIC', name: '합성 데이터 PCB', active: true }
const time = '2025-01-05T03:25:00Z'

export const summaryRow: Schema['InspectionSummary'] = {
  id,
  created_by: null,
  product: metadata,
  process: { ...metadata, name: '합성 공정' },
  inspected_at: time,
  source_kind: 'direct_image',
  source_id: null,
  ai_judgment: 'review_required',
  ai_defect_types: [],
  unknown_anomaly: true,
  execution_status: 'incomplete',
  bundle_id: pin,
  external_judgment: null,
  external_defect_type: null,
  human_final_judgment: null,
  human_final_defect_type: null,
  review_status: 'pending',
  review_revision: 0,
  display_judgment: 'review_required',
  image_available: true,
}
export const system: Schema['SystemInfo'] = {
  app_version: '1.0.0',
  database: { status: 'ready', revision: 'synthetic' },
  storage: { status: 'ready' },
  timezone: 'Asia/Seoul',
  model: { status: 'ready', bundle_id: pin, error: null, redistribution_verified: false },
  limits: { page_size: 50 },
}
const types: Schema['TypeFrequency'][] = [
  { code: 'cold_solder', name: '냉납', count: 12, proportion: 0.4 },
  { code: 'misalignment', name: '위치이탈', count: 8, proportion: 8 / 30 },
  { code: 'short', name: '쇼트', count: 5, proportion: 5 / 30 },
  { code: 'missing', name: '부품 누락', count: 3, proportion: 0.1 },
  { code: 'tombstone', name: '툼스톤', count: 2, proportion: 2 / 30 },
]
const ids = [id, ...[1, 2, 3, 4].map((n) => id.slice(0, -1) + n)]
const rows: Schema['InspectionSummary'][] = ids.map((rowId, n) => ({
  ...summaryRow,
  id: rowId,
  product: { ...metadata, name: `${metadata.name}-${n + 1}` },
  display_judgment:
    (['review_required', 'normal', 'defective', 'normal', 'inference_failed'] as const)[n] ?? null,
}))
export const dashboard: Schema['Dashboard'] = {
  summary: {
    total: 120,
    normal: 80,
    defective: 30,
    review_required: 8,
    inference_failed: 2,
    ai_counts: { normal: 80, defective: 30, review_required: 8, inference_failed: 2 },
    human_counts: { normal: 0, defective: 0 },
    ai_human_agreement: { numerator: 0, denominator: 0, sample_count: 0, rate: null },
  },
  recent_inspections: rows,
  recent_history: rows,
  top_defects: types,
  distribution: {
    types,
    occurrence_count: 30,
    untyped_inspection_count: 0,
    unknown_anomaly_inspection_count: 3,
    known_defect_region_count: 30,
  },
  trend: Array.from({ length: 5 }, (_, i) => ({
    date: `2025-01-0${i + 1}`,
    normal: 12 + 2 * i,
    defective: 4 + i,
    review_required: i ? 2 : 0,
    inference_failed: i % 2,
    total: 16 + 3 * i + (i ? 2 : 0) + (i % 2),
  })),
}
export const detail: Schema['InspectionDetail'] = {
  ...summaryRow,
  image: {
    width: 120,
    height: 60,
    media_type: 'image/jpeg',
    sha256: pin,
    original_filename: null,
    byte_size: 100,
    url: `/api/v1/inspections/${id}/image`,
  },
  inference_error: null,
  inference_reason_codes: ['unknown_anomaly'],
  inference_elapsed_ms: null,
  latest_review: null,
  import_origin: null,
  ai_evidence: {
    schema_version: 1,
    request_id: id,
    bundle_id: pin,
    source_id: null,
    source: { width: 120, height: 60, format: 'JPEG', sha256: pin },
    state: 'review_required',
    execution: 'incomplete',
    quality: 'supported',
    domain: 'supported',
    coverage: {},
    reasons: ['unknown_anomaly'],
    failures: [],
    rejected_candidates: [],
    provenance: {},
    research_only: true,
    deployment_eligible: false,
    research_normal_candidate: true,
    elapsed_ms: 4,
    objects: [
      {
        roi: {
          roi_id: id,
          original_size: [120, 60],
          original_box: [10, 8, 46, 33],
          crop_bounds: [8, 6, 48, 35],
        },
        detector: {},
        classification: null,
        anomaly: { raw_score: 0 },
        decision: { rule: 'unknown_anomaly' },
        failures: [],
        overlapping_rois: [],
        research_normal_candidate: true,
      },
    ],
  },
}

export const signedIn: Schema['SignedIn'] = {
  id,
  username: 'fixture-admin',
  display_name: 'Fixture Admin',
  status: 'active',
  role: 'admin',
  created_at: time,
  updated_at: time,
  approved_at: time,
  approved_by: null,
  last_login_at: time,
  password_changed_at: time,
  password_reset_required: false,
  absolute_expiry: 2147483647,
}
