const reasons: Readonly<Record<string, string>> = {
  coverage_unknown: '검사 대상 전체가 검출됐는지 확인할 기준이 없습니다.',
  quality_unknown: '촬영 품질이 검사 기준에 맞는지 확인되지 않았습니다.',
  domain_unknown: '제품과 촬영 조건이 적용 범위에 속하는지 확인되지 않았습니다.',
  object_review_required: '검출된 영역 중 검토가 필요한 영역이 있습니다.',
  missing_evidence: '영역의 자동 판정에 필요한 근거가 부족합니다.',
  no_detections: '검출기가 검사 영역을 찾지 못했습니다.',
  no_valid_rois: '판정에 사용할 수 있는 검사 영역이 없습니다.',
  defective_object: '검출된 영역에서 불량 근거가 확인됐습니다.',
  unknown_anomaly: '이상 근거가 기준을 넘었으며 불량 유형은 미확정입니다.',
  conflicting_known_defects: '모델의 불량 근거가 서로 일치하지 않습니다.',
  partial_failure: '일부 추론 단계가 완료되지 않았습니다.',
  inference_failures: '판정에 필요한 추론을 완료하지 못했습니다.',
  detector_failed: '검사 영역 검출을 완료하지 못했습니다.',
  required_model_failed: '영역 판정에 필요한 추론을 완료하지 못했습니다.',
  detector_localization_policy: '영역의 위치 근거가 판정 기준을 충족하지 못했습니다.',
  classifier_normal_evidence: '분류 모델의 정상 근거가 부족합니다.',
  anomaly_operating_evidence: '판정에 필요한 이상 탐지 근거가 부족합니다.',
}

export function decisionExplanations(codes: readonly string[]) {
  return [...new Set(codes.flatMap((code) => (Object.hasOwn(reasons, code) ? [reasons[code]] : [])))]
}
