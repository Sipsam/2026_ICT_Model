# Inspection dashboard

Sign in at `/login`. New accounts register at `/register` and wait for an administrator to assign a role. The account menu shows your role and links to your profile. Reviewers and administrators can save final judgments and see the authenticated reviewer in revision history. [Account guide](authentication.md)

## V2 Task 2 frontend design

Step 11 설계. PDF 12쪽의 하단 구현결과 예시에서 좌측 좁은 네이비 사이드바, 제목과 우측 필터·업로드 버튼, 한 줄 5개 KPI, 가운데 최근 검사 이미지 스트립·도넛과 집계 표, 하단 추이·TOP 5·최근 검사 이력의 조밀한 배치를 확인했다. 예시의 테마와 정보 순서를 채택한다. 실제 제목은 **AI 기반 반도체·전자부품 외관불량 판정 대시보드**로 하고 기간·제품 드롭다운과 **업로드** 메뉴(검사 이미지, CSV/Excel)를 우측에 둔다. PDF의 임의 건수, 날짜, 증감률, 예시 유형 및 정확도는 데이터로 사용하지 않는다. [과제 2 출처와 추적표](application-design.md#과제-2-요구사항과-검증)

### Dashboard layout

```text
┌─ 네이비 사이드바 ─┬─ 페이지 제목                         기간 · 제품 · 업로드 ─┐
│ 대시보드           │ 총 검사   정상   불량   재검토 필요   AI·사람 판정 일치율   │
│ 검사 관리          ├────────────────────────────────┬───────────────────────────┤
│ 데이터 입력        │ 최근 검사 이미지 및 판정         │ 불량 유형별 분포           │
│ 검사 결과          │ 상태 필터, 썸네일, 원본 ROI        │ 도넛과 유형·건수·비율 표     │
│ 불량 유형 관리     ├─────────────────┬───────────────┴────┬──────────────────────┤
│ 데이터 관리        │ 기간별 검사 추이  │ 불량 유형 TOP 5     │ 최근 검사 이력        │
│ 모델 관리          │ 정상/불량/그 외   │ 유형·막대·건수       │ 검사·제품·일시·판정   │
│ 통계 분석          │                  │                     │                     │
│ 설정              │                  │                     │                     │
│ 시스템 상태        │                  │                     │                     │
└───────────────────┴──────────────────┴─────────────────────┴─────────────────────┘
```

1440px 기준 사이드바 208px, 본문 여백 24px, 12열 grid와 16px gap을 사용한다. 중앙은 7:5, 하단은 4:3:5 비율이다. 최근 검사 이미지는 최대 5장, 이력은 최대 5행을 먼저 표시하고 상세 경로에 연결한다. 1280px 이하에서 중앙 패널과 하단의 순차 배치를 허용하고, 1024px 미만에서 접을 수 있는 사이드바와 독립 표 스크롤을 사용한다. 소형 화면에서도 필터·검토에 접근할 수 있다. 사이드바 하단 상태는 `GET /api/v1/system`의 DB·저장소·모델 readiness와 서버 연결 성공 여부를 표시한다. 상태는 텍스트와 아이콘을 함께 쓰며 네트워크 실패나 오래된 결과를 정상으로 표시하지 않는다.

KPI는 DB 집계 기준과 분모를 표시한다. 일치율에 비교 가능한 AI/사람 판정 쌍이 없으면 `—`와 사유를 제공한다. 분포 도넛은 유형 표를 함께 표시하고 선 그래프에 대체 요약과 날짜별 표를 제공한다. 차트 범례에서 검토와 실패를 구분하고 제출 화면에서 중단을 표시한다. 공통 범위에서 결과가 없으면 안내와 업로드 진입을 표시한다. 로딩은 같은 높이의 skeleton, 실패는 재시도 버튼과 안전한 요청 ID를 제공한다. 이미지가 없는 외부 이력은 이미지 없음 상태로 표시한다. 개발 fixture는 별도 DB/프로필과 **합성 데이터** 표기로 구분한다. [집계와 분모](inspection-database.md#evidence-decisions-and-aggregation)

### Design tokens

| Token | 값과 사용 |
| --- | --- |
| `sidebar / sidebar-text / sidebar-active` | `#101F35` / `#E2E8F0` / `#1D4ED8` |
| `canvas / surface / border` | `#F5F7FA` / `#FFFFFF` / `#DCE3EC` |
| `text / muted / primary / focus` | `#17243A` / `#475569` / `#1D4ED8` / `#2563EB` |
| `normal` | `#166534` on `#DCFCE7` |
| `defective` | `#B91C1C` on `#FEE2E2` |
| `review` | `#92400E` on `#FEF3C7` |
| `failed / neutral` | `#334155` on `#E2E8F0`, 실패 아이콘 |
| `chart categorical` | `#1D4ED8`, `#0F766E`, `#B91C1C`, `#B45309`, `#6D28D9`, 범례·텍스트 병행 |
| `font / hierarchy` | 시스템 한국어 글꼴(Noto Sans KR 설치 시 우선, 맑은 고딕/Apple SD Gothic Neo fallback), 기본 14/20px, 표 13/18px, 페이지 제목 24/32px, 카드 제목 15/22px, KPI 26/32px |
| `spacing / radius / controls` | 4px 단위, 본문 카드 16px 내부 여백, 8px 카드 radius, 6px 입력 radius, 36px control, 표 행 최소 40px, 1px border, 2px focus ring |

Tailwind theme에 의미 기반 CSS 변수로 둔다. 상태 패턴·아이콘·텍스트를 병행하고 키보드 탐색, 명시적 label 및 읽기 순서와 일반 텍스트 대비 4.5:1을 검증한다. 폰트와 필수 assets는 네트워크 의존성이 없어야 한다. 이미지 overlay는 원본 크기의 SVG viewBox, 같은 aspect ratio, 실제 렌더링 영역 및 원본 `xyxy`를 사용한다. 원본 바이트의 EXIF와 브라우저 좌표 해석이 어긋나지 않는지 fixture로 검증한다. 영역 포커스는 대응 표와 상호 강조하고, 원본 탐지 이미지에는 합성 데모 장식을 적용하지 않는다.

### Pages and navigation

| 메뉴 / SPA 경로 | 주요 화면과 완료 흐름 |
| --- | --- |
| 대시보드 `/` | 기간·제품, KPI, 최근 이미지와 ROI, 분포/추이/TOP 5, 이력. 카드 선택으로 해당 필터의 이력 진입 |
| 검사 관리 `/inspection-management` | 단건/배치 선택, 파일 미리보기, 제품·공정·검사일시 및 선택 식별자, 전송 및 처리(완료 수), 항목별 오류와 결과 링크. 429 후 같은 키 사용 |
| 데이터 입력 `/data-import` | CSV/XLSX 선택 → 시트/열 미리보기 → 다섯 필드·값 매핑 → 행 오류와 중복 확인 → 확정 → 저장/중복 수와 이력 링크 |
| 검사 결과 `/results`, `/results/:inspectionId` | 최신 결과 또는 검토 대기 목록. 상세는 원본/ROI·실행 상태·사유·모델/정책 출처, 영역별 알려진 유형과 분류 신뢰도, 이상 근거, 검토 및 이력. 보정 confidence와 raw anomaly score를 의미별 레이블로 제공 |
| 불량 유형 관리 `/defect-types` | 고정 대표 taxonomy, 정의·빈도 및 관련 이력 링크. 외부 유형 매핑은 데이터 입력에서 수행 |
| 데이터 관리 `/data-management` | 제품·공정·기간·유형·판정·검토 상태 필터, cursor 페이지, 상세 및 CSV/XLSX 내보내기 |
| 모델 관리 `/model-management` | 활성 bundle과 3개 구성 모델, 검증/준비 상태, score semantics, 신뢰성 및 연구/배포 자격 표시. 읽기 전용 |
| 통계 분석 `/analytics` | 제품별 건수, 유형 추이와 반복 발생, 검사량, 검토 적체, AI·사람 판정 비교와 유효 표본 수 |
| 설정 `/settings` | 제품/공정 생성·이름 수정·비활성화. 적용 timezone, 용량 제한, 런타임 및 모델 설정 읽기 전용 |

검토 담당자는 상세에서 AI 증거와 최종판정·유형·메모를 나란히 보고 저장한다. 확인·수정은 같은 동작이며 새 revision과 시각을 기록한다. 충돌은 최신 이력을 불러와 비교한다. 정상 후보는 재검토 상태와 모델 사유를 표시하고, 유형 미확정 및 이상 증거를 별도 상태로 표현한다. TanStack Query는 필터·페이지와 제출 상태를 query key에 포함하고 성공한 변경 후 관련 detail/history/dashboard/statistics를 갱신한다. TanStack Table은 서버 필터·페이지를 사용한다. React Hook Form/Zod로 입력 안내를 제공하고 최종 검증 권한은 서버에 둔다. [API 및 DTO](rest-api.md#v2-application-api-design)

## Step 14 frontend foundation

`frontend/src/styles/theme.css` implements the design tokens above with a
Tailwind 4 theme and system Korean fonts. The dashboard uses the five KPI cards
and the 7:5 and 4:3:5 panel layouts at 1440px. At 1280px and below the panels
reflow. Below 1024px the sidebar opens in a keyboard-accessible drawer. Tables
scroll within their cards. The recent image strip and history link to the
inspection detail. The detail uses the encoded JPEG/PNG pixel grid, the API's
original `xyxy` boxes and integer crop bounds. Using a table row highlights its
box and crop. Charts include numeric and textual alternatives.

The shared shell exposes all nine menu routes. Dashboard reads, judgment
filtering and cursor history, inspection detail, submission status lookup,
defect distribution, inspection volume, model metadata and active product and
process lookups are connected. Shared form fields use React Hook Form and Zod
where validation is needed. Submission, imports, review saves, catalog edits,
full analytics and export screens are Step 15 workflows. The dashboard period
control offers the server default and rolling 7- and 30-day intervals using
offset-bearing timestamps. Date buckets and displayed inspection times use the
application timezone when system information is available.

`src/app` owns routing and providers. `src/features` contains page views.
`src/components` houses the UI primitives, layout, states, charts, tables and
original-image overlay. `src/lib` and `src/hooks` contain the API, query,
submission and form foundations. `src/types` contains the generated contracts.
`frontend/tests` contains component tests, synthetic browser fixtures and live
proxy smoke tests. [Runtime and verification commands](runtime.md#step-14-frontend-runtime)

### Live backend data

The dashboard, analytics and defect-type screens use the Step 13 endpoints.
Dashboard totals use one stored inspection per row. The saved AI
and latest human counts are separate from the display counts. Agreement
returns the number of matching decisions, the number of eligible complete
AI?human pairs, the sample count and a null rate for an empty denominator.
A defect can count once for each distinct displayed type. ROI counts and
unknown-anomaly counts have separate fields. Trends use local day buckets
with zeroes for empty dates. Recurrence summarizes counts by product, process,
type and day. [Aggregation rules](inspection-database.md#evidence-decisions-and-aggregation)

## Step 15 application workflows

| Screen | Local application workflow |
| --- | --- |
| Dashboard | Select the product and period for all five KPIs, recent images with stored ROI overlays, distribution, trends and recent history. The review KPI links to the pending review queue. Agreement shows matching decisions, eligible pairs and sample count. |
| 검사 관리 | Select or drop JPEG/PNG files, remove files before submission, assign a product, process and inspection time, and optionally give each image a source ID. Recover the latest receipt in the same browser tab or reopen the receipt URL. Item order matches upload order and persisted results remain accessible after partial failure or interruption. |
| 데이터 입력 | Upload UTF-8 CSV with optional BOM or XLSX, select a sheet, map columns and judgment and defect values, then validate. Editing the mapping requires fresh validation. Confirm the server's plan to store new rows and skip identical duplicates. |
| 검사 결과 | Inspect the original image, original-coordinate box and integer crop bounds. Select a region to see its detector, classifier and anomaly evidence. Save a new human review revision and compare with the latest revision if another review was saved first. |
| 데이터 관리 | Apply server-side product, process, time, judgment, review, defect, execution, source and bundle filters. Cursor navigation supports next and previous. CSV and XLSX download the applied filter scope. |
| 불량 유형 관리 · 통계 분석 | Browse the five fixed types, untyped defects and unknown anomaly signals. Filter counts, daily volume, frequency, repeat occurrences and agreement by product and period. |
| 모델 관리 · 설정 | Read the active bundle metadata and readiness. Register, rename, deactivate or reactivate products and processes. Existing inspection records keep their catalog links. |

Local date inputs use the browser's timezone and send an offset-aware instant.
Reporting buckets follow the application timezone. Spreadsheet timestamps
without offsets use the explicitly selected IANA timezone. The API reports
a bounded sample of mapped records and row errors, so the conflict list
reflects the returned errors. The server's plan ID determines commit eligibility.
Raw anomaly scores keep their model units and missing score values display as
unavailable. Original images may be absent from imported records.

Run these workflows on the same FastAPI origin using `--app-root` and
`--frontend-dist`. The browser can directly open and refresh registered routes,
including inspection details. The Vite development proxy remains available.
[Build, launch and verify](runtime.md#step-16-integrated-web-runtime). Step 17 covers
the execution package and operator materials. [Runtime and browser tests](runtime.md#step-15-browser-workflows)

## Historical dashboard reference

This page records historical research and commands. Use the original checkout to reproduce legacy CLI or API workflows. [Historical source and guide](https://github.com/Sipsam/2026_ICT_Model/blob/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/inspection-dashboard.md)

The dashboard provides both interactive image inspection and read-only history
for the local inspection API. It uses the existing version 1 upload, history,
detail, statistics, model catalog, and export endpoints with either the file or
SQLite repository. FastAPI serves the HTML, CSS, and JavaScript with the API.
No frontend build is required.

## Start locally

With the existing API extra available, run this command from the project environment.

```text
python -m ict_pipeline.api
```

Open [the dashboard](http://127.0.0.1:8000/dashboard). Use the configured port if `ICT_API_CONFIG` changes it. The dashboard is served on loopback binds only. If you configured `ICT_API_TOKEN`, expand **API access**, enter the token, and select **Apply filters**. The page sends it in the Authorization header and keeps it only in page memory. API access to all records and staged originals follows the server's access rules. Keep the service and data roots private. See the [REST API access controls](https://github.com/Sipsam/2026_ICT_Model/blob/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/rest-api.md#storage-and-access-controls).

The default model catalog includes `mock-empty` and `mock-defect`. Submit a local JPEG or PNG through the [API upload examples](https://github.com/Sipsam/2026_ICT_Model/blob/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/rest-api.md#curl-examples), choose **Simulated inspections**, and apply the filters. Mock mode uses Pillow and runs without trained weights. The overview and history open in the **Real inspections** view, which excludes mock records. The simulated view contains only mock records, labels the rows and details as simulated, and leaves their stored outcomes and reasons intact.

## Run an inspection

Use **Inspection workspace** to choose or drag and drop a JPG or PNG, preview
its dimensions, select an available model returned by `GET /v1/models`, and run
the existing single or multimodal upload endpoint. The page blocks duplicate
submissions while inference is active and does not show failed HTTP requests as
stored history.

Faster R-CNN and image-only inputs use the uploaded image directly. Image-only
and Sensor Concat results render their sigmoid score bars separately from
detection boxes; scores are explicitly uncalibrated sigmoid outputs. Sensor
Concat additionally accepts the five documented channel values and capture
timestamp. Sending sensor evidence requires a matching server-owned
PairingReceipt and capture-time sensor policy. Missing or mismatched evidence
returns the existing API validation error. The UI does not bypass pairing or
present unverified fusion as a paired result.

The dashboard sends `schema_version`, `model_id`, `request_id`, and `source_id`
on every inspection. It adds `sample_id` only to multimodal FPN requests;
Faster R-CNN requests use the ordinary `/v1/inspections` endpoint and do not
include multimodal fields. Browser `datetime-local` values are interpreted in
the browser's local timezone and converted with `Date`/`toISOString()` before
upload. Invalid or nonexistent local times are rejected instead of being
appended with an ambiguous `Z` suffix.

**Run available models and compare** submits the available finalized detector
and FPN arms sequentially. Sensor Concat is included only when sensor evidence
is complete. A failed model does not hide successful comparison results.

## Browse inspections

- Filter by UTC date, outcome, canonical defect class, detector family, exact public model ID, or exact version 4 inspection UUID. The settings apply to both overview and history. Mock records have no detector family.
- Filter by submitted image, sensor, or paired evidence. Product details show the scored branch, sensor usability, weight status, and pairing fingerprint separately from the original-image detection overlay. Sensor-only records display their product evidence without an image. Untrained and unavailable product rows remain visible in history and are excluded from production statistics.
- The default range includes today and the previous 29 UTC dates. **From** and **Through** are inclusive calendar dates. Choose up to 366 days per query. The trend includes zero-count days for nonempty results.
- Total inspections counts records. Total detections counts retained boxes. Defect distributions show both counts for each class. A class filter selects matching inspections, and the overview includes every class detected on those inspections. The detector chart groups by public model ID.
- Use **Rows**, **Sort**, **Previous**, and **Next** to page through history. Equal timestamps are ordered by inspection UUID. JSON and CSV buttons export the current filtered page from the server. Use `ict history export` for a full export. The JSON export and detail view preserve both schema versions.
- Select **View** on a record to see its outcome, reason, identifiers, image descriptor, detection coordinates, thresholds, and available model and checkpoint provenance. Expand **View versioned JSON** for the complete stored record. Use Tab to move through controls and Escape to close the detail dialog. When the image is available, focusing a detection highlights its box.
- **Refresh data** reruns the applied query. Auto-refresh defaults to Off and can run every 1, 2, or 5 minutes while the tab is visible and no detail or export is open. The same date range remains active across refreshes.
- **Input sources → Check source status** requests one snapshot of the configured stream, current queue depth, and source health. It uses the applied API token and has no polling timer. Replay records carry alignment evidence under **View versioned JSON**. [Input streaming](input-streaming.md)

## Original images

The API keeps image dimensions, format, and SHA-256 in each successful record.
Set `image_root` in the JSON file selected by `ICT_API_CONFIG` to opt in to
automatic original-byte retention. If omitted, record behavior remains unchanged
and the dashboard reports the original image as unavailable.

For example, use the following settings with a dedicated private staging
directory writable only by trusted operators.

```json
{
  "storage_backend": "sqlite",
  "storage_root": "outputs/inspection-api",
  "image_root": "outputs/inspection-originals"
}
```

When enabled, the server verifies the decoded image, writes the upload atomically
by lower-case SHA-256 basename, and uses `.jpg` for JPEG or `.png` for PNG.
Duplicate SHA-256 files are reused only after exact byte verification. The image
is retained only when record persistence succeeds; partial temporary files are
removed, and a conflicting staged file prevents a new record from being
published. Client-provided filenames and paths are never used. An inspection UUID
is the only identifier used by the browser's image request. The server resolves
that UUID through the repository and checks the staged file's hash, format, and
original dimensions before serving it. Staged originals require private storage
capacity and backup management separate from record retention.

Boxes follow the original encoded pixel grid, including when a JPEG has EXIF orientation metadata. The image and overlay resize together with the same aspect ratio. The detection list retains class names, confidence scores, and coordinates when the original is unavailable. Failed records may have no image descriptor.

## Limits

The dashboard displays persisted records. Failed HTTP uploads or inference requests that only returned an error do not appear in history. Standalone `ict inspect` reports are separate artifacts. Statistics and pages come from separate reads, so totals or page membership can change during live writes or retention. File-backed history scans records for most queries. For larger collections, use the [indexed SQLite repository](inspection-database.md#historical-database-reference).

The dashboard uses standard browser modules and dialogs in recent desktop browsers. Run the lightweight backend and frontend tests from the repository root.

```text
python -m pytest -m "not cpu_backend and not real_data_smoke" -k "not real_data_regression"
node --test tests/dashboard.test.mjs
```

Node.js is used for the frontend tests only. The backend dashboard tests need the existing API and test extras.
