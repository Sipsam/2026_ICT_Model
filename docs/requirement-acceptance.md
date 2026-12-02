# 과제 2 인수표 · ICT Application v0.2.0

원본은 로컬 `docs/특화산업연계 수요기반 참가기업 모집.pdf`이다.
SHA-256 `a7a0254a95e8ce2c920bf4cdab2391ae3ed2b3b9cb1fdeed512e8de3a275e8cd`를
확인하고 11–12쪽의 텍스트와 렌더링을 대조했다. 12쪽 시안은 화면과 업무
흐름의 참고 자료로 활용했다. 시안의 통계는 인수 지표에 포함하지 않았다.

아래 API의 업무 경로에는 `/api/v1` 접두사가 붙는다. 구현 파일은
`src/ict_pipeline/` 기준이다. 웹 경로의 구현은
[`frontend/src`](../frontend/src)에 있다. AI 연구의 Selection, Policy 및
외부 진단은 데이터, 단위와 라벨 의미가 다르다.

| ID · 원본 쪽 · 구분 | 원본 요구 | 구현 및 화면 | API · 코드 · SQLite | 검증 근거와 실제 결과 | 한계 | 상태 |
| --- | --- | --- | --- | --- | --- | --- |
| G01 · 11 · 목표 | 대표 검사 이미지로 경량 정상·불량 판정과 주요 불량 유형 분류 | 검사 관리와 검사 상세 | 제출, 상세, `/v1/predictions` · `inspection/visual.py` · `inspection`, `model_inference`, `inspection_region` | 보존된 P0 지표 및 격리 CPU 추론에서 불량, 모델 근거, ROI 확인 | 일반 이미지 자동 정상 제한과 현장 적격성 미충족 | Partially satisfied |
| G02 · 11 · 구현 | 제품·공정의 이미지와 검사결과를 공통 항목으로 입력·정리 | `/inspection-management`, `/data-import`, `/results` | 제출, 가져오기, 상세 · `app/submissions.py`, `app/imports.py` · `inspection`, `inspection_image`, `import_job` | 브라우저에서 이미지와 CSV/XLSX를 처리하고 DB에 저장한 뒤 출처별 조회 | 합성 협력사 입력 | Passed |
| G03 · 11 · 구현 | 이미지 기반 정상·불량 및 대표 유형 판정 기초 모델 | `/results/:inspectionId`, `/model-management` | `/v1/models`, `/v1/predictions` · `inspection/visual.py` · `model_inference`, `inspection_region` | 고정 번들로 자동 불량과 검토 상태를 검증 | G01의 자동 정상 제한 적용 | Partially satisfied |
| G04 · 11 · 구현 | AI 판정 및 품질담당자 확인 결과를 함께 관리 | `/results/:inspectionId` | `/inspections/{id}/reviews` · `app/routes.py` · `model_inference`, `human_review` | 담당자 저장 후 최초 AI 결과와 ROI·근거의 구조 동일성, 인증 주체, 최신 리비전 확인 | 과거 검토는 표시 이름으로 구분 | Passed |
| G05 · 11 · 구현 | 유형별 발생 현황과 반복 패턴을 웹에서 조회 | `/`, `/analytics`, `/defect-types` | `/dashboard`, `/analytics`, `/defect-types` · `app/reporting.py` · `inspection`, `human_review` | 합성 검사의 검사 단위 통계, 유형·기간 추이와 최근 이미지 조회 | 현장 패턴이나 인과관계는 별도 평가 | Passed |
| F01 · 11 · 입력 | CSV와 Excel 검사결과 업로드 | `/data-import` | `/imports` · `app/imports.py` · `import_job` | UTF-8 BOM CSV 및 다중 시트 XLSX, 잘못된 워크북 거부 | XLSX 지원 | Passed |
| F02 · 11 · 입력 | 제품 검사 이미지 업로드 | `/inspection-management` | `/inspection-submissions` · `app/routes.py`, `app/submissions.py` · `inspection_submission`, `inspection_image` | 브라우저 이미지 제출·진행·복구, 실제 CPU 파일 제출, 원본 바이트 동일성 | 대표 포맷 JPEG·PNG | Passed |
| F03 · 11 · 표준화 | 제품코드·검사일시·공정·판정·불량유형 매핑 | `/data-import` | `/imports/{id}/preview`, `/imports/{id}/commit` · `app/imports.py` · `import_job`, `import_record`, `inspection` | 열·값·시트 매핑, 전체 필드 저장, 중복·만료 계획 검증 후 재시도 | 외부 판정은 외부 기록으로 보존 | Passed |
| F04 · 11 · 전처리 | 크기 조정, 관심영역 설정 및 기본 정규화 | `/results/:inspectionId` | 제출, 원본 조회 · `inspection/visual_geometry.py`, `inspection/portable_predictors.py` · `inspection_image`, `inspection_region` | P0 모듈 실행 및 EXIF 브라우저 픽셀 정렬 확인. 원본 파일 비교 | ROI 자동 탐지, 모델별 변환 | Passed |
| F05 · 11 · AI | 이미지에서 정상·불량 및 대표 불량유형 판정 | `/results/:inspectionId` | 제출, 상세 · `inspection/visual.py` · `model_inference`, `inspection_region` | P0 불량과 검토 레코드 확인. 연구 정상 신호는 별도 표시 | 일상 이미지 자동 최종 정상 제한 | Partially satisfied |
| F06 · 11 · HITL | 품질담당자의 AI 확인·수정 및 최종판정 저장 | `/results/:inspectionId` | 검토 · `app/routes.py` · `human_review`, `audit_event` | 합성 흐름에서 판정 변경·충돌·리비전, 실제 P0 결과에 최종 정상 저장 및 최초 근거 대조 | 최종 판정 책임은 검토자 | Passed |
| F07 · 11 · 대시보드 | 유형별 건수, 판정 및 검사이력 | `/`, `/analytics`, `/results` | 대시보드, 통계, 목록 · `app/reporting.py` · `inspection`, `human_review` | 브라우저의 신규 검사·가져오기 전후 집계, 데이터 없는 상태, 필터 적용 대조 | AI·사람 일치율은 비교 가능 쌍을 기준으로 집계 | Passed |
| F08 · 11 · 조회 | 제품·기간·유형 조회 및 Excel 출력 | `/results`, `/data-management` | 목록, `/exports/inspections.xlsx`, `/exports/inspections.csv` · `app/reporting.py`, `app/routes.py` · `inspection` | 브라우저에서 필터 적용 결과와 CSV/XLSX 다운로드 행 비교, 커서 이동 | 기본 시간대 Asia/Seoul | Passed |
| M01 · 12 · 범위 | 대표 제품·검사공정 1종 | `/settings`, `/inspection-management` | `/products`, `/processes` · `app/routes.py` · `product`, `inspection_process` | PCB SMT 제품·공정 등록과 이미지 제출 | 산업 현장 규격은 별도 | Passed |
| M02 · 12 · 범위 | 대표 불량 유형 3–5종 정의 | `/defect-types` | `/defect-types` · `app/reporting.py` · `inspection`, `inspection_region` | 냉납·위치이탈·쇼트·누락·툼스톤 계약과 화면 확인 | 기타 결함에 대한 유형 분류 성능 제한 | Passed |
| M03 · 12 · 연구 | 공개·기존·합성 이미지 기반 학습·검증 데이터셋 | 연구 데이터 계약 | CLI 준비·평가 · `data/prepared_dataset.py` · 해당 없음 | AI Hub 71900 v1.1, 분할과 지문을 보존 기록에서 확인 | 독립 Tier A Final Test 및 Verified Normal 미확보 | Passed |
| M04 · 12 · 흐름 | 업로드 → 전처리 → AI → 담당자 → 시각화 | 검사 관리, 상세, 대시보드 | 제출, 검토, 대시보드 · `app/routes.py` · `inspection`, `inspection_region`, `human_review` | 격리 UI 워크플로와 실제 P0 제출·검토 저장 | 자동 정상은 G01 적용 | Passed |
| M05 · 12 · 연구 | 분류 또는 이상탐지 3종 이상 비교, MVP 적용 모델 선정과 선정 근거 | Architecture D 선정 보고 | `/v1/models` · `evaluation/composition.py` · 해당 없음 | Selection 기준 다수 분류·이상탐지 후보 및 24개 조합 기록 대조, RF-DETR Large 512·ConvNeXt V2-Tiny·Sharded PatchCore 확인 | 단계별 지표 단위가 다름 | Passed |
| M06 · 12 · 웹 | 정상·불량 여부, 유형, AI 신뢰도 및 주요 결과 표시 | `/results/:inspectionId` | 상세 · `inspection/visual.py` · `model_inference`, `inspection_region`, `human_review` | ROI·점수·검토를 표시하고 AI와 사람 판정을 각각 저장 | P0 일반 이미지 최종 정상 제한 | Partially satisfied |
| M07 · 12 · 검증 | 합성·테스트 데이터로 기능 및 기초 판정 성능 검증 | 브라우저·API·DB 회귀 및 개발 지표 | 통합 API와 포터블 번들 · `tests/`, `frontend/tests/` | 합성 기능 회귀, 기존 개발 지표 감사 및 제한된 실추론 | 전체 개발 세트 재평가와 독립 Final Test 미수행 | Passed |
| D01 · 12 · 제출 | 공정·불량 유형·선정 벤치마크 보고서 | `benchmark.pdf`, [편집 원본](step17/benchmark.html) | 해당 없음 | 보존 개발 비교 및 격리 Vultr 실행 증거로 PDF 5쪽 생성 | 개발·합성·실행 성능 별도 | Passed |
| D02 · 12 · 제출 | 이미지 검사 및 협력사 통합 실행 패키지 | Windows CPU ZIP, wheel, 사전 빌드 UI | 런처 및 Alembic · `scripts/package_application.py`, `scripts/prepare_application.py` | 한글·공백 경로에 압축 해제, Node 없는 새 가상환경 설치, 관리자 생성, P0 검사·검토·가져오기·출력과 재시작 후 기록 비교 | Python 3.11.9 x64 및 의존성, 모델 설치 또는 검증된 기존 Workspace 필요 | Passed |
| D03 · 12 · 제출 | 운영·실증 매뉴얼 5쪽 내외 | `manual.pdf`, [편집 원본](step17/manual.html), [사용자 안내](inspection-interface.md) | 해당 없음 | 실제 격리 브라우저 화면과 사용자 안내를 담은 A4 5쪽 PDF 생성 | 보여 주는 데이터의 성격을 캡션에 명시 | Passed |

| ID · 원본 쪽 | 기대효과 | 근거 | 한계 | 상태 |
| --- | --- | --- | --- | --- |
| E01 · 11 | 미세·비정형 불량 사전 선별 가능성 | 개발 소형 ROI 검출 및 외부 진단 | 실물 생산 조건·미확인 유형 일반화 부족 | Partially satisfied |
| E02 · 11 | 검사자 판단 편차 완화와 정리 업무 효율화 | 표준 항목과 이중 판정 이력, 파일 매핑 | 담당자 편차 및 시간 절감의 현장 측정 없음 | Not verified |
| E03 · 11 | 공개·합성 자료를 통한 기술적 구현과 현장 적용 가능성 | 모의 업무와 기존 개발 표본 P0 CPU 검사 실행 | 기업 현장 데이터에서 타당성 미확인 | Partially satisfied |
| E04 · 11 | 후속 기업 품질 시스템 연계 기반 | REST 계약과 표준화 SQLite 레코드 | 실제 장비 또는 사내 시스템 연결 미시험 | Not verified |

팀이 추가한 인증·승인·RBAC·세션, 보안, 감사, 운영 HTTPS, 장애 처리,
패키지 릴리스 절차는 별도 제품 인수 범위다. 원본의 정상·불량 판정 요구도
그대로 평가한다. 연구용 정상 후보, ROI 분류기의 `normal`, AI 판정,
담당자 최종 정상은 각각 독립적인 상태다. 360개 Step 21 후보의 인수 게이트는
통과하지 않았으며 P0가 유지된다.

[검증 근거](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/requirement-acceptance.md) · [모델 및 평가](models.md)
