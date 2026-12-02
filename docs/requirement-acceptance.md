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
| D03 · 12 · 제출 | 운영·실증 매뉴얼 5쪽 내외 | `manual.pdf`, [편집 원본](step17/manual.html), [시연](step23-demo.md) | 해당 없음 | 실제 격리 브라우저 화면과 사용자 안내를 담은 A4 5쪽 PDF 생성 | 보여 주는 데이터의 성격을 캡션에 명시 | Passed |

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

## Step 23 검증 근거

- 배포 기준선 `f8dfa9c`에 대해 Python 집중 회귀 85 Passed, 1 Skipped.
  광범위 기준선은 421 Passed, 1 Failed, 4 Skipped, 33 deselected.
  실패는 역사적 센서 임베딩 통계 모드의 비트 단위 동일성 단언이다.
  배포하는 이미지 전용 경로와 센서 코드는 분리되어 있으며 센서 코드 수정은 없다.
- v0.2.0 Python 집중 회귀도 85 Passed, 1 Skipped였다. Node 잠금 설치,
  TypeScript, ESLint, Vitest 12개, OpenAPI drift, Vite 생산 빌드와 Python
  컴파일은 통과했다. Ruff 동일 설정은 기준선 377건, v0.2.0 373건을
  보고했다. 수정한 Python 도구의 남은 1건은 기존 런처 최상위 예외 처리다.
- Edge 통합 브라우저 기준선은 합성 업무 10 Passed·2 Skipped, 승인 기반
  인증 업무 1 Passed였다. 합성 시험은 실제 FastAPI 및 SQLite에 연결하며
  모델 추론은 결정적 합성 예측기다. API 실패·커서·Busy의 일부는 모의 응답으로 확인했다.
  변경 후 Busy·오류 상세·오래된 가져오기 계획과 검토 충돌의 복구를 다시 실행했다.
- 1920×1080, 1440×900, 1280×720, 1024×768, 768×1024, 390×844에서
  로그인·가입 및 업무/관리 화면 90건을 직접 탐색했다. 전체 문서 가로
  스크롤 여부와 모바일 탐색, EXIF ROI 정렬을 확인했다. 전면 접근성 적합성,
  모든 상태 조합과 보조 기술 검증은 **Not verified**이다.
- 운영 HTTPS 기준선에서 TLS·로그인·등록 SPA, 보호 API와 이미지 권한,
  문서/DB/체크포인트 비노출, 관리자 인증, 로그아웃 후 세션 거부를 확인했다.
  모델 ID는 인증된 모델 API에서 확인했다. 운영 DB 읽기 전용 확인에서
  `0002_authentication`, WAL, `integrity_check=ok`, FK 위반 0이었다.
- Linux 격리 실행은 4 vCPU, PyTorch 2.9.1+cu126의 CPU 경로,
  intra/inter 4/1, 동일 개발 이미지 2회로 수행했다. 시작부터 준비까지 22초,
  추론 6.924/6.749초, 접수부터 완료 확인까지 7.215/7.298초, ROI 2/2,
  원본 바이트와 검토 전후 AI 근거 동일성을 확인했다.
- Windows 소스 클린 설치, 초기 관리자 생성과 재실행 시 계정 보존,
  런처와 실제 CPU 결과를 확인했다. Linux와 동일한 개발 이미지의
  추론 14.503/8.888초, 완료 확인 14.870/8.998초, ROI 2/2였다.
  앱의 번들 준비는 77.00초였다. 패키지 설치 작업과 동시에 측정한
  제한된 결과이며 절대적인 하드웨어 비교에 사용하지 않는다.
- 합성 데모 CSV/XLSX 각 10행을 실제 FastAPI 및 SQLite에 확정하고
  제품·출처 목록과 필터 CSV/XLSX에서 각각 20행을 대조했다.
- 압축 해제한 v0.2.0 배포본에서 `setup.bat`로 Python 의존성을 설치하고
  `start.bat`로 실행했다. 초기 관리자 생성과 재실행 시 계정 보존,
  번들 초기 준비 64.24초, 실제 P0 추론 10.349초와 ROI 2개를 확인했다.
  검토 후 최초 AI 근거와 원본이 유지됐고 실제 배포 데모 파일 20행이
  가져오기·조회·두 출력 형식에서 일치했다. 39.48초 재시작 후 검사,
  리뷰, 집계, 계정 및 감사 이력을 확인했다. 두 번째 종료 시 Uvicorn은
  정상 종료했고 배치의 종료 확인 프롬프트는 자동화에서 종료했다.
- 모델 ZIP의 로컬 SHA-256과 GitHub 공개 자산 Digest는
  `7bd09665bafe0bf4b274f9c56f1b6ff6ceca25724516ae77b9a7e32b3cc1752d`로
  일치한다. 1,883,503,273바이트, Portable `88cc2baf…a613`,
  Research `bf5e7287…d747d`. 연구용 플래그와 원래 모델 구성은 유지된다.

## 수정한 결함

| ID · 등급 | 재현 / 기존 결과 | 기대 동작 및 원인 | 수정 및 회귀 |
| --- | --- | --- | --- |
| QA-01 · P2 | 신규 AppRoot에 설치하고 완료 메시지의 지시대로 시작하면 로그인 화면에서 사용할 관리자가 없다. | 서버가 앱 루트를 잠그기 전에 같은 루트에서 관리자 생성이 필요하다. 설치 완료 메시지에 인증 도입 이후의 절차가 빠져 있었다. | DB 업그레이드 후 기존 관리자 유무를 읽고, 최초 설치일 때 앱 루트가 포함된 명령을 출력한다. 기존 관리자 보존은 bootstrap 계약과 새 설치 검증에서 확인한다. |
| QA-02 · P2 | 오래된 가져오기 계획을 확정하거나 검사 Busy/검토 충돌을 일으키면 내부 코드 또는 영문 응답이 주요 화면에 보인다. | 사용자가 기술 코드를 읽지 않고 다음 행동을 결정해야 한다. 공통 오류 상태가 API 코드와 메시지를 바로 표시했다. | 한국어 대응 안내와 펼침식 기술 상세를 제공한다. Edge 테스트로 Busy 재시도 키, 검토 충돌 및 가져오기 계획 재검증을 확인한다. |
| QA-03 · P2 | Python 잠금의 배포 도구 두 개에 권고가 조회된다. | 영향은 로컬 패키지 도구 경로에 해당한다. 이미지·CSV·XLSX의 HTTP 업로드는 해당 설치·압축 해제 도구를 호출하지 않는다. | Windows 잠금의 `setuptools`와 `wheel`만 패치 버전으로 갱신했다. 재감사에서 PyPI 조회가 된 핀의 권고 0개, PyTorch 전용 인덱스의 2개 빌드는 미검증이다. |

[setuptools 권고](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w) · [wheel 권고](https://github.com/pypa/wheel/security/advisories/GHSA-8rrh-rw8j-w5fx)

## 라우트 범위와 개별 검증

| 화면 또는 API | Step 23 증거 | 확인하지 못한 범위 |
| --- | --- | --- |
| `/`, `/analytics`, `/defect-types` | 데이터가 있는 실제 합성 앱과 빈·로딩·오류 응답, 유형 및 일별 추이, 수치 단위, 검토 후 일치 집계 | 모든 날짜 경계와 제품·공정별 조합 |
| `/inspection-management`, `/results`, `/results/:inspectionId` | 제출·중단 복구·Busy 키, 원본·ROI·근거·리비전, 검토 권한, 실제 CPU 및 UX 회귀 | 모든 브라우저·하드웨어와 장시간 부하 |
| `/data-import`, `/data-management` | UTF-8 BOM, XLSX 시트, 행 매핑·중복·오래된 계획, 필터 CSV/XLSX와 행 대조 | 모든 문자 인코딩 및 외부 제공 워크북 변형 |
| `/settings`, `/model-management` | 제품/공정 생성·상태·권한, 활성 번들과 연구 플래그 조회 | 일부 제품·공정 변경 조합의 브라우저 직접 조작 |
| `/login`, `/register`, `/pending-approval`, `/403`, `/profile` | 가입·승인 대기·승인·권한 경로·로그아웃, 204 및 세션 관련 pytest | 모든 인증 상태의 모든 화면 폭 |
| `/admin/users`, `/admin/audit-logs` | 직접 URL과 새로고침, 역할 지정, 계정 차단 및 검토자 귀속, 운영 익명 경계 | 모든 이벤트의 운영 계정 재현 |
| `/health`, `/ready`, `/v1/models`, `/v1/predictions[/batch]` | 모델 API 전용과 통합 모드 회귀, 통합 모드 인증, HTTPS 공개 준비 상태, ACL | 신규 생산 부하 벤치마크 |
| 미등록 SPA·API·정적 자산, 운영 `/docs`, `/redoc`, `/openapi.json` | 등록 경로만 HTML 제공, 미등록 경로·비공개 파일 및 문서 거부 | 외부 독립 보안 감사 |

업무 API 정책 등록을 전체 검사하는 테스트와 역할 매트릭스 테스트를
실행했다. 통합 모드는 승인된 조직 구성원의 조회를 허용한다. 오퍼레이터의
내보내기와 검토, 뷰어의 모델 추론, 비관리자의 카탈로그·계정·감사 로그
변경은 거부된다. 테스트에는 세션 토큰 다이제스트, 세션 폐기, 요청
Origin/CSRF, 로그인 제한과 오래된 DB의 마이그레이션이 포함된다.

[연구 비교와 외부 진단](gpu-training-pilot.md) · [Step 17 인수 기록](step17/requirement-acceptance.md) · [시연](step23-demo.md)
