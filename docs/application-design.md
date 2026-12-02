# Step 11 · Task 2 통합 품질검사 애플리케이션 설계

Step 22 integrates user accounts, server-side sessions and role checks into the same FastAPI process. The deployment uses Caddy for HTTPS and FastAPI for authentication, authorization and actor attribution. [Authentication design](authentication.md)

Step 11에서 설계를 확정했고 Step 12에서 Portable Bundle, Step 13에서 통합 업무 백엔드를 구현했다. 기준 브랜치는 `refactor/image-only-v2`, 소스 기준점은 `71bd212edfa264438f5f0f447b1557928ec3456b`이다. 조사 시 로컬과 원격이 일치했고 현재 트리에는 V2 모델 API와 CLI가 있다. 통합 앱과 React 프런트엔드는 신규다.

Step 12의 모델 API는 설치된 기본 P0와 명시적으로 선택한 Portable 또는 Research Bundle을 사용한다.
학습 Workspace가 없는 환경의 설치와 시작 명령은 [Portable Bundle 설치](artifact-management.md#install-and-run-offline)를 참조한다.
`--app-root`는 업무 API를 활성화한다. `--frontend-dist`를 함께 지정하면 같은 FastAPI에서 Vite Production Build를 서빙한다.

## 과제 2 요구사항과 검증

「특화산업연계 수요기반 참가기업 모집.pdf」의 PDF 뷰어 기준 11·12쪽을 직접 확인했다. 11쪽은 과제 2의 개발기능, 12쪽은 MVP 구현범위, 산출물 및 구현결과 예시를 담고 있다. 확인본 SHA-256은 `a7a0254a95e8ce2c920bf4cdab2391ae3ed2b3b9cb1fdeed512e8de3a275e8cd`이다. 원본은 로컬 참고 자료로 관리한다.

| PDF 요구사항 | 현재 V2에서 재사용 | 신규 범위와 인수 증거 |
| --- | --- | --- |
| p.11 CSV·Excel 검사결과와 제품 이미지 업로드, 제품코드·검사일시·공정·판정·불량유형 매핑 | JPEG/PNG 업로드 검증, 이미지 모델 API | Step 13/15에서 시트/열 미리보기 → 값 매핑 → 검증 → 중복 확인 → 확정, 직접 이미지 단건/배치 저장. 외부 제출값과 AI 증거의 출처 확인 |
| p.11 크기 조정, ROI 설정, 기본 정규화 및 이미지 기반 정상·불량과 대표 유형 판정 | 기존 모델의 resize, 탐지 기반 ROI 설정·crop, 모델별 정규화, 보정 및 결합 | Step 12/13에서 동등한 입력·점수·판정 계약 확인. ROI 좌표는 원본 기준. 임의 수동 ROI 편집은 범위 밖 |
| p.11 품질담당자 확인·수정과 최종판정 저장 | 구조화된 AI 판정·이유·실행 상태 | Step 13/15에서 사람 판정 추가 후 AI evidence의 동일성 및 검토 이력 확인 |
| p.11 웹 대시보드, 불량유형별 발생건수, 반복패턴, 판정과 검사이력, 제품·기간·유형 조회 및 Excel 출력 | 모델 응답과 연구용 시각화 출력 | Step 13/15에서 DB 집계, 추이·반복 조회, 화면과 CSV/XLSX 조회 조건 일치 확인 |
| p.12 대표 제품·검사공정 1종 및 확인 가능한 불량 3–5종 | PCB SMT 솔더 접합부 외관검사 및 대표 불량 5종 | Step 15/17에서 제품·공정 메타데이터로 PoC 대상 한 조합을 등록하고 동일 분류 체계로 시연 |
| p.12 공개·기존 샘플 또는 가상·합성 이미지 기반 데이터셋, 분류/이상탐지 모델 3종 이상 비교 및 MVP 적용모델 1종 선정과 근거 | 기존 PreparedDataset, 분류·이상탐지 비교와 선정 기록, 최종 Architecture D 조합 | Step 17 벤치마크 산출물에서 공정·유형·선정 근거·한계를 연결. 앱은 검증된 단일 활성 조합을 사용 |
| p.12 업로드 → 기본 전처리 → AI 판정 → 담당자 확인 → 시각화의 단방향 흐름. 정상·불량, 유형, 신뢰도, 주요 결과를 보여 주는 웹 프로토타입 | 추론 결과와 ROI 점수 | Step 15/16에서 전체 브라우저 흐름, 원본 좌표, 보정 점수의 의미와 누락값 표시 확인 |
| p.12 합성·테스트데이터 기능 검증과 기초 판정성능 검증 | 기존 시험·진단 및 보존된 집계 근거 | Step 17에서 합성 앱 E2E와 기존 성능 보고를 재현 가능한 방식으로 연결. 독립 최종 Test는 별도 승인 범위 |
| p.12 벤치마크 보고서, 검사·협력사 데이터 통합 실행 패키지, 실무자 운영 및 PoC 시연 매뉴얼 약 5쪽 | [모델 비교](models.md#v2-independent-evaluation-and-calibration), [연구 결과](gpu-training-pilot.md#v2-step-10-research-delivery) | Step 17 실행 패키지, 모델 준비 절차, PoC 매뉴얼 및 기능 인수표 |

## 모듈과 요청 흐름

```text
frontend/
  package.json, package-lock.json, vite.config.ts
  src/
    app/                  라우터와 AppShell
    components/ui/        필요한 shadcn/ui 컴포넌트
    features/             dashboard, inspection, imports, history 등
    lib/                  API 클라이언트와 공통 검증
  dist/                   Vite 빌드 출력, Git 제외
src/ict_pipeline/
  cli.py                  기존 ict 진입점
  api/                    기존 FastAPI 팩터리, Model API, 공통 추론 실행/HTTP 보호
  app/
    routes.py, schemas.py   /api/v1 라우터와 Pydantic 입출력
    submissions.py          제출과 이미지·AI 결과 저장
    repository.py           메타데이터, 검토, 이력 공통 조회
    imports.py, reporting.py  스프레드시트, 집계, 내보내기
    settings.py, storage.py, lifecycle.py, commands.py
    db/                     SQLAlchemy Core, 트랜잭션과 Alembic revision
  inspection/             기존 VisualInspector 및 bundle 검증, portable 검증 진입점
  models/                 기존 registry와 backend predictor
tests/                    기존 회귀 및 신규 앱 통합 테스트
```

하나의 `ict serve`가 하나의 FastAPI 팩터리를 사용해 Uvicorn 단일 프로세스·워커·HTTP 포트(기본 `127.0.0.1:8000`)를 실행한다. 기존 옵션만 쓰면 모델 API 모드다. `--app-root`로 업무 API 모드를 활성화한다. `--frontend-dist`와 `--app-root`는 절대 경로를 받는다. 두 옵션을 함께 지정하면 서버가 모델을 초기화하기 전에 빌드 manifest, `index.html` 및 참조 자산을 검증한다. API 모드에서 UI 경로는 404다. 모델 초기화 실패 시 기존 `/ready`는 503이고 DB가 준비된 통합 앱의 이력·검토·가져오기는 사용 가능하다. 잘못된 DB revision은 통합 모드 시작 오류다.

```mermaid
flowchart LR
    Browser --> FastAPI
    FastAPI --> Static[StaticFiles / SPA]
    FastAPI --> Model["/v1 · stateless"]
    FastAPI --> App["/api/v1 · persistent"]
    App --> DB[(SQLite)]
    App --> Images[Private image store]
    Model --> Admission[Shared admission and inference worker]
    App --> Admission
    Admission --> Engine[VisualInspector]
    Engine --> Predictors[RF-DETR / ConvNeXt / PatchCore]
```

`cli.py` → `bundle_commands.serve_command` → `api.visual_app.create_visual_app`의 lifespan이 `load_bundle`로 모델을 한 번 로드한다. `api.admission.InferenceAdmission`이 busy 확인, 작업 실행과 취소 시 슬롯 반환을 담당한다. 기존 Model API와 업무 제출은 공통 multipart 보호 및 `inspect_upload`을 사용한다. 요청 메타데이터 스키마는 라우터별로 두고, 슬롯 획득은 이미지 요청의 본문 읽기 전 동일 위치에서 수행한다. 기존 바이트/픽셀/차원 제한, 검증·decode·에러 매핑 및 결과 정규화를 재사용한다. 한 worker에서 배치를 순서대로 실행하며 슬롯 대기열 없이 `429`와 `Retry-After`를 반환한다. 작업이 제출되면 disconnect 후에도 완료까지 슬롯을 유지한다. 앱의 내구성 작업은 완료 또는 복구 가능한 중단 상태를 기록하며, DB 작업·시트 파싱은 별도 제한된 I/O 경로로 처리한다. 기존 예산 체크는 Torch 연산 중 강제 중단을 보장하지 않는다.

통합 앱은 같은 프로세스에서 이 실행 인터페이스를 호출한다. 기존 stateless Model API도 외부 호출자를 위해 유지한다. 두 API는 하나의 predictor set, bundle identity 및 실행 슬롯을 공유한다. 이미지 전처리와 점수·판정 계산의 소유자는 모델 엔진이다. [Model 및 Application API](rest-api.md)

## 기술 스택과 설치

| 계층 | 선정 범위와 호환성 기준 |
| --- | --- |
| Python/HTTP | Python 3.11 기준. 현재 `api` extra와 Pydantic 2 유지. 로컬 3.11.9에서 FastAPI 0.165.0, Starlette 1.10.0, Uvicorn 0.55.0, Pydantic 2.14.4, python-multipart 0.0.34 확인 |
| 저장·가져오기 | SQLAlchemy 2.0 계열과 Alembic 1.x, 표준 `sqlite3`, 표준 `csv`, 기존 openpyxl 3.1.5 기준 및 XLSX XML 방어용 defusedxml. Windows는 IANA timezone 변환에 `tzdata`를 사용한다. Python 3.11의 SQLite 트랜잭션 모드를 명시적으로 구성하고 신규 묶음으로 설치/마이그레이션 검증. [SQLite dialect](https://docs.sqlalchemy.org/en/20/dialects/sqlite.html) · [Alembic batch](https://alembic.sqlalchemy.org/en/latest/batch.html) · [openpyxl](https://openpyxl.readthedocs.io/en/stable/) |
| 브라우저 빌드 | Node 24 LTS 및 npm, React 19, TypeScript 5.9, Vite 8, 해당 Vite용 React 플러그인 6, Tailwind CSS 4와 Vite 플러그인, shadcn/ui 소스 컴포넌트, Lucide React. 로컬 Node 24.22.1/npm 11.19.1 확인. [Node releases](https://nodejs.org/en/about/previous-releases) · [Vite 8](https://vite.dev/blog/announcing-vite8) · [shadcn/ui](https://ui.shadcn.com/docs/tailwind-v4) |
| 앱 UI | React Router 7, TanStack Query 5, TanStack Table 8, React Hook Form 7과 `@hookform/resolvers` 5 및 Zod 4, Recharts 3와 React에 맞춘 `react-is`. 공개 registry 메타데이터에서 Node 24, Vite 8, React 19가 선정 패키지의 엔진·peer 범위에 들어감을 확인했다. Step 14 clean install, typecheck, build 후 정확한 패치 및 transitive 버전을 lockfile에 저장 |
| 모델 | RF-DETR 1.12.1, timm 1.0.26, anomalib 2.6.2, Lightning 2.6.6 및 Torch 2.9.1 / TorchVision 0.24.1부터 검증. 추론용 의존성 범위는 Step 12에서 확정. [기존 런타임과 wheel 선택](runtime.md) |

DB 및 XLSX 추가분은 `app` extra로 제공한다. 모델 패키지와 CPU wheel 선택에는 기존 Portable profile을 적용한다. Redis·Celery·PostgreSQL·Node 운영 서버·Kubernetes는 도입 범위에서 제외한다.

1. 이 저장소 한 개를 clone하고 릴리스 브랜치 또는 태그를 checkout한다.
2. Python 3.11 가상 환경을 구성한 뒤 기기별 lock으로 CPU/CUDA wheel 및 프로젝트 API·App·모델 의존성을 설치한다. `pip check`와 `ict doctor --device cpu` 또는 승인된 CUDA 기기를 확인한다.
3. `npm --prefix frontend ci`와 `npm --prefix frontend run build`로 `frontend/dist`를 생성한다. 개발 중에는 `npm --prefix frontend run dev`로 Step 13 API와 연동한다. [Step 14 실행 및 검증](runtime.md#step-14-frontend-runtime)
4. 별도의 승인된 전달 경로에서 Portable Bundle을 복원하고 독립적으로 전달받은 ID로 확인한다. 모델 준비 경로는 외부 Workspace이며 Git은 코드와 lock을 전달한다.
5. 로컬 디스크에 별도 앱 데이터 root를 두고 `ict app db upgrade --app-root <absolute-app-root>`로 초기화한다. Step 13에서는 `ict --workspace <model-workspace> serve --app-root <absolute-app-root>`로 업무 API를 실행하고 `/docs`에서 확인한다.
6. Step 16에서는 `ict --workspace <absolute-model-workspace> serve --bundle <workspace-reference> --expected-bundle-id <portable-id> --app-root <absolute-app-root> --frontend-dist <absolute-dist>`를 실행하고 `http://127.0.0.1:8000/`을 연다. 로그인한 뒤 시스템 패널에서 모델·DB 상태를 확인한다. 익명 `/ready`는 준비 상태를 제공하며, 모델 식별자는 [인증된 모델 API](rest-api.md#http-contract)에서 확인한다.

## Step 14 구현

읽기 화면, 검사 상세 ROI 및 제출 상태 복구 기반을 공통 셸로 제공한다.
실제 FastAPI OpenAPI에서 TypeScript 경로·DTO와 응답 검사 계약을 생성한다.
TanStack Query는 필터·cursor를 키에 포함하고 요청 취소 신호를 전달한다.
변경 요청의 자동 재시도를 끄고 검토·가져오기 확정 후 읽기 캐시를 무효화한다.
제출 상태는 백엔드의 `running`, `completed`, `interrupted`를 그대로 따르며 종료 후 폴링을 멈춘다.
[대시보드 구조](inspection-dashboard.md#step-14-frontend-foundation)

## Step 15 업무 화면

이미지 제출, CSV/XLSX의 열·값 매핑 및 검증, 사람 검토와 리비전 이력,
검사 이력 필터·내보내기, 제품·공정 관리와 통계 분석을 기존 업무 API에 연결했다.
원본 ROI와 점수별 의미를 검사 상세에서 확인할 수 있다. 브라우저의 읽기와
쓰기 요청은 기존 Vite 개발 프록시를 경유한다.
[화면별 동작과 한계](inspection-dashboard.md#step-15-application-workflows)

## Step 16 정적 서빙 설계와 Step 13 운영 경계

API, 상태, OpenAPI와 문서 경로를 먼저 등록한다. `app.frontend`는 프로젝트 모듈이다. Vite base는 `/`이며 빌드에 포함된 해시 assets만 `/assets`의 StaticFiles로 마운트한다. 서버는 루트와 Router에 등록된 SPA 경로에서만 HTML을 제공한다. GET/HEAD HTML 탐색, 직접 링크 및 새로고침을 지원한다. `/api`, `/v1`, `/health`, `/ready`, `/docs`, `/redoc`, `/openapi.json` 및 정적 경로는 fallback에서 제외한다. 서버에 직접 요청한 미등록 UI 경로, 없는 API 및 자산은 구조화된 HTTP 404다. 브라우저 내 Router가 미등록 경로를 만나면 기존 오류 화면을 표시한다. `index.html`은 `no-cache`, 해시 리소스는 `public, max-age=31536000, immutable`, API와 검사 이미지는 `no-store`다. HTTP middleware는 검증된 정적 응답에만 정적 캐시 정책을 적용한다.

빌드 root와 Workspace는 실행 위치와 독립적으로 지정한다. `app.frontend`는 manifest에 등록된 해시 자산만 허용하고 링크와 재분석 지점을 거부한다. 빌드와 업무 데이터 및 모델 Workspace는 서로 분리하며 실행 중 검증된 빌드 파일을 고정한다. 브라우저는 상대 API 경로로 같은 origin을 사용한다. 개발 Vite는 loopback에 띄우고 API와 상태 경로를 FastAPI로 프록시한다. 프록시는 Host를 대상 loopback으로 맞추고 신뢰하는 개발 origin만 검사해 일치하는 target Origin을 전달한다. 공개 CORS는 추가하지 않는다.

MVP는 로컬 OS 사용자 한 명이 운영하며 사용자 계정·역할 관리 화면은 범위 밖이다. 감사 행의 actor는 서버 설정의 로컬 운영자 식별자다. 사용자별 신원 확인은 외부 접근 단계의 조건이다. 통합 모드는 loopback 전용이며 현행 peer/Host/Origin 검사에 더해 브라우저 변경 요청의 same-origin을 확인한다. 기존 모델 API 단독 모드의 bind 계약은 [현행 설명](rest-api.md#errors-and-operating-limits)을 따른다. 통합 모드의 외부 허용은 별도 검증된 인증·TLS·접근 제한·보안 검증이 생긴 뒤 다룬다. 연구 자격은 `research_only=true`, `deployment_eligible=false`다.

## 구현 순서와 검증

| 단계 | 선행 조건과 실제 변경 범위 | 완료 기준 |
| --- | --- | --- |
| 11 통합 설계 | 기준 소스 및 PDF 확인, 설계 문서와 색인 | 요구사항 → 신규 범위 → 인수 테스트 연결, 보존 계약 명시, 문서 링크와 diff 검증 |
| 12 Portable Bundle | 신뢰된 원본 Workspace와 검증 핀 확보 후 artifact projection, loader 인증 및 CPU/CUDA 매트릭스 | 연구 verifier 회귀, 변조 거부, 학습 데이터 없는 offline 부팅, 비교 및 자원 영수증. 플랫폼별 검증 상태 기록 |
| 13 Application Backend | Step 11 스키마/API와 Step 12 loader 인터페이스. SQLAlchemy/Alembic, 저장과 검토, 공통 실행 객체, 통계와 입출력 | migration 및 강제 중단 복구, 동시 경합·idempotency·첨부 무결성, 검토 감사, 모델 API 회귀와 앱 API 계약. 합성 predictor로 검증 가능 |
| 14 Frontend Foundation | 확정 API fixture·디자인 토큰. lock, Router, Query, AppShell, 공통 UI | clean build, typecheck, 키보드 포커스, 한국어 레이아웃, fixture를 외부 데이터와 격리. Step 13 상세 구현과 독립 검증 가능 |
| 15 Dashboard and Features | Step 13 조회·쓰기 계약과 Step 14 UI. 9개 화면 및 DB 집계 연결 | 업로드/가져오기 → 검토 → 이력/통계 → XLSX에서 동일 레코드 추적, 빈 상태와 실패 상태 검증 |
| 16 Unified Serving | 단계 13–15 통합. StaticFiles와 SPA fallback + `ict serve` | 단일 포트·predictor 초기화 1회. 직접 탐색/새로고침, 정적 404/API 404, 캐시, 잘못된 build, 다른 작업 디렉터리, OpenAPI 및 개발 proxy 검증 |
| 17 검증·패키징·매뉴얼 | 검증된 타깃 runtime과 승인된 artifact 전달, 빌드 lock과 운영 기록 | 새 checkout으로 준비부터 브라우저까지 재현, 실행 패키지·모델 보고서·약 5쪽 PoC 매뉴얼, 테스트 및 모델 한계를 명시 |

API 회귀는 `tests/test_visual_api.py`, 엔진 회귀는 `tests/test_visual_inspection.py`를 기반으로 한다. 새 테스트는 임시 SQLite와 별도 파일 root, 작은 JPEG/PNG/CSV/XLSX 및 결정적 fake predictor를 사용한다. 경합/취소/재시작 시 슬롯·결과·파일 상태와 동일 idempotency key를 검증한다. import 공격면, DB foreign key, export 수식, 검토 충돌, API 오류/보안, 이미지 overlay와 React 접근성은 경계별로 검증한다. 브라우저 smoke는 빈 DB와 명시적으로 표시한 합성 환경에서 진행한다. 승인된 artifact 사용과 CPU/CUDA 호환성 시험은 별도 작업이며 실제 학습이나 Final Test를 포함하지 않는다. [데이터 설계](inspection-database.md) · [UI](inspection-dashboard.md) · [Portable Bundle](artifact-management.md#v2-portable-inference-bundle-design)
