# Inspection REST API

## V2 visual inspection API

The V2 image-only service runs the same detector ? ROI ? classifier and anomaly ? fusion engine as
`ict inspect --visual-config` with one detector, one ROI classifier, and one
ROI anomaly detector. The model API accepts source IDs and returns evidence and
verdicts synchronously. Model API uploads are handled in memory. The optional [application API](#v2-application-api-design) provides persistence, review and reporting.

### Publish and serve

Use the existing optional `api` dependencies and the backend extras for the
selected runs. Set the device and execution budgets in the core runtime
configuration. This PowerShell example uses an existing
[visual YAML](models.md#v2-integrated-visual-inspection).
For an evaluated composition, the [composition study](models.md#v2-end-to-end-composition-evaluation)
produces `visual-config.json` with the predicted-ROI calibration and Policy pins.
Use the same Workspace when exporting or serving its reference bundle.

~~~powershell
$ws = 'D:/ict-workspace'
$export = ict --workspace $ws export --visual-config visual.yaml | ConvertFrom-Json
ict --workspace $ws bundle verify $export.bundle --expected-bundle-id $export.bundle_id
ict --workspace $ws bundle info $export.bundle
ict --workspace $ws inspect image.png --bundle $export.bundle --request-id image-001
ict --workspace $ws serve --bundle $export.bundle --expected-bundle-id $export.bundle_id
~~~

Relative YAML, image, and manifest paths resolve against the Workspace.
Export publishes `outputs/bundles/<bundle_id>/bundle.json` after checking
artifact bindings and initializing all three predictors. The manifest records
workspace-relative dependencies, checkpoint hashes, input and score contracts,
runtime requirements, licenses, and system exposure. The ID covers the
effective configuration, artifact identities, and inspection engine code.
`bundle verify` rechecks the manifest and references without initializing
predictors. Serve performs both checks at startup. An engine or score contract
change can require a fresh export. Keep source artifacts and their verification
dependencies available and immutable while serving.

The Research Bundle export contains the Workspace reference manifest. Portable
schema 1 packages selected checkpoints and runtime contracts for inference in
a separate Workspace. Install the pinned ZIP with `ict bundle install` and run
`ict serve` to load the installed P0. Explicit `--bundle` and
`--expected-bundle-id` select a custom portable or research bundle. The same
FastAPI lifecycle and request admission control apply to both types.
Portable responses carry the active portable ID and expose
`source_research_bundle_id` in model metadata and prediction provenance.
Research eligibility continues to apply. [Installation and verification](artifact-management.md#install-and-run-offline)

### HTTP contract

| Method and path | Behavior |
| --- | --- |
| GET /health | Returns 200 when the HTTP application is running. |
| GET /ready | Returns 200 with `status: ready` after verification and initialization, or 503 with `status: not_ready`. Model-only mode and eligible signed-in application sessions receive bundle or startup error details. Anonymous application responses have `bundle_id: null` and `error: null`. |
| GET /v1/models | Returns the active bundle and model IDs, scales, detection task, class order, fingerprints, evidence status, and eligibility. In integrated mode this is a protected model identity lookup for all active roles. Anonymous requests receive 401. |
| POST /v1/predictions | One multipart file in `image`. Optional text field `details` contains a JSON object. |
| POST /v1/predictions/batch | Repeated multipart files named `images`. Optional text field `details` contains `{"items":[...]}` in upload order. |
| GET /openapi.json | Returns the live API schema. `/docs` offers the interactive UI. |

Each image metadata object accepts `request_id`, `source_id` for external
correlation, and `domain` for the declared imaging domain. Request IDs use
ASCII. An optional `X-Request-ID` header identifies the HTTP request. For a single image,
`details.request_id` takes precedence once metadata is validated. In a batch,
the header identifies the envelope and each image has its own supplied or
generated request ID. Supply one metadata entry per image when using
`details`. Request IDs are correlation identifiers and carry no deduplication
semantics.

~~~powershell
curl.exe http://127.0.0.1:8000/ready
curl.exe -H "X-Request-ID: request-001" -F "image=@image.png" http://127.0.0.1:8000/v1/predictions
curl.exe -H "X-Request-ID: lot-001" -F "images=@first.png" -F "images=@second.jpg" http://127.0.0.1:8000/v1/predictions/batch
~~~

### Evidence and decisions

Responses use `schema_version: 1` and include the image dimensions and SHA-256
under `source`, bundle ID, elapsed milliseconds, verdict in `state`, and
execution status in `execution`. Verdicts can be `normal`, `defective`,
`review_required`, or `inference_failed`. An incomplete result can preserve
confirmed defect evidence alongside failed stages. Interpret the verdict with
coverage, quality, domain, reason codes, and failures. Readiness and deployment
eligibility are separate fields.

Each object has an ROI identifier, original-image pixel-edge `xyxy` boxes
and actual integer crop bounds. The origin is the top left. Boxes identify
inspection regions or components according to the detection task. Detector
scores are per-box confidence, classification scores are softmax in class
order, and anomaly `raw_score` uses the model's native scale. Detector calibrated
evidence concerns localization. The classifier's `calibrated_defect_score` is
`1 - P(normal)` after calibration, and P0 also requires a non-normal argmax.
Anomaly `calibrated_score` is populated by logistic calibration.
`normal_quantile`
is a rank against the calibration normal population. Inapplicable scores
are `null`. Supplied-ground-truth ROI diagnostics use the
`supplied_roi_diagnostic` status and stay outside integrated fusion signals.
An object can flag `unknown_anomaly` with a null known defect type. The known
type vocabulary follows the model metadata class order. A classifier assignment on
an Other Defect can be a binary hit and a typing error. Treat
`research_normal_candidate` as evidence for review. P0 has no approved
coverage contract for production auto-normal.

For box overlays, ROI maps and the original-image anomaly response, use
`ict inspect --bundle ... --visual-output outputs/visual --visualize`. The
HTTP API returns structured evidence. Heatmaps indicate model response over
valid regions. Pixel-level segmentation has not been verified.

### Errors and operating limits

| HTTP status | Error codes or results |
| --- | --- |
| 200 | Structured inspection, including review and partial failure. A batch carries each item's `status` and `inspection` or `error`. |
| 400 | `malformed_request` for invalid multipart structure, unexpected fields, or too many files. |
| 403 | `local_access_required` when a loopback server receives an external Host, Origin, or peer. |
| 408 | `upload_timeout` after 15 seconds of multipart reading. |
| 413 | `request_too_large`, `image_too_large`, `image_dimensions_exceeded`. |
| 415 | `unsupported_media_type` for a non-multipart request or `unsupported_image_format` for unsupported image bytes. |
| 422 | `invalid_request` for metadata errors or `invalid_image` for empty, corrupt, animated, or unsupported orientation or color inputs. |
| 429 | `busy` while another upload or inference is active. Retry after the `Retry-After` interval. |
| 500 | `prediction_failed` if the detector cannot produce an inspection, or `internal_error` for an unexpected failure. |
| 503 | `bundle_not_ready`, `incompatible_bundle`, `model_initialization_failed`, or `resource_exhaustion`. |

Request errors carry `request_id`, `error.code`, and `error.message`. Once
the batch envelope is accepted, an invalid image leaves sibling results
available. Defaults are 32 MiB per request, eight images per batch, and
8192 pixels per dimension. The bundle profile supplies the per-file byte and
decoded pixel limits, with ceilings of 64 MiB and 25 million pixels.
Content-Length can reject a request early and the stream is independently
bounded. Image format is identified from bytes. Upload filenames are ignored.

The app initializes predictors once and uses one worker thread, including
sequential processing within a batch. The admission slot remains occupied
until running inference finishes even if the caller disconnects. Runtime
budget checks run between inspection stages and cannot preempt an active
Torch operation. Shutdown waits for the inference worker. Health and
readiness remain available while inference runs.

`ict serve` binds to loopback by default. A non-loopback `--host` requires
an explicit choice. On loopback the CLI checks the peer, Host, and Origin.
Use authentication, TLS, network restrictions, and
reverse-proxy limits before external deployment. Real PCB performance,
predicted-ROI calibration, production coverage, and external deployment
security remain unverified.



## Backend integration

ICT validates and decodes images, localizes inspection regions, applies the
ROI predictors and frozen calibration and fusion, and returns verdicts, model
metadata and execution status. The backend should persist the original
business identifier, the bundle ID, and the machine verdict separately from
the human review outcome. Retry overload with the same business correlation
ID if appropriate and handle deduplication in the application.

The service's `/openapi.json` defines current envelopes. Nested detector,
classification, anomaly and decision records contain model-specific fields.
Consumers should tolerate added nested evidence and handle missing scores as
null. This example shows an error response for a synthetic malformed upload.

```json
{"request_id":"fixture-001","error":{"code":"invalid_image","message":"Send a valid single-frame JPEG or PNG matching its MIME type and image limits."}}
```

The stable fields for programmatic handling are `request_id` and
`error.code`. The human-readable message follows the service implementation.

The older persistence, streams and dashboard API is documented with its
original code. [Historical REST contract](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/rest-api.md)

## V2 Application API design

Step 13 구현 계약. 아래 경로는 모두 `/api/v1` 아래에 둔다. 기존 `/health`, `/ready`, `/v1/models`, `/v1/predictions[/batch]`는 그대로 제공하며 stateless다. 앱은 기존 model catalog 계약을 사용하므로 별도의 model listing API가 필요 없다. 기존 API의 OpenAPI, 오류코드, 응답 schema 및 요청 제한을 회귀 테스트로 확인한다. [통합 구조](application-design.md)

| Method + path | Request | Success |
| --- | --- | --- |
| GET `/dashboard` | 공통 기간·제품·공정 필터 | 200 `Dashboard`: `summary, recent_inspections, distribution, trend, top_defects, recent_history` |
| POST `/inspection-submissions` | multipart `images` 필드 반복(단건도 1개), JSON text `details: {items: [InspectionInput]}` 및 `Idempotency-Key` | 202, `Location`, `Submission`. 내구성 기록을 만든 뒤 1개 실행 슬롯에서 순차 처리 |
| GET `/inspection-submissions/{id}` | UUID | 200 `Submission`: `id, state, item_count, completed_count, items[{index, inspection_id?, error?}]`. 종료 후 확인 및 동일 키 조회 지원 |
| GET `/inspections` | 공통 필터 + cursor/limit | 200 `Page<InspectionSummary>` |
| GET `/inspections/{id}` | UUID | 200 `InspectionDetail`: 요약, 이미지 메타데이터, 모델 evidence, 출처 정보와 최신 검토 |
| GET `/inspections/{id}/image` | UUID | 200 검증된 JPEG/PNG, 이미지 미보유 404 |
| GET `/inspections/{id}/reviews` | cursor/limit, revision 역순 | 200 `Page<Review>` |
| POST `/inspections/{id}/reviews` | `{expected_revision, final_judgment, final_defect_type?, note}` | 201 `Review` 및 최신 revision. 미검토는 기대 revision 0 |
| GET, POST `/products`, `/processes` | 조회 `active?`, cursor/limit. 생성 `{code, name}` | 200 `Page<Metadata>`, 201 `Metadata` |
| GET, PATCH `/products/{id}`, `/processes/{id}` | PATCH `{name?, active?}` | 200 `Metadata`. 비활성화 후에도 기존 검사에서 코드 조회 가능 |
| POST `/imports` | multipart `file` 1개와 `Idempotency-Key` | 201 `ImportJob`: ID, 상태, 만료, `sheets[{name, columns, sample_rows}]` |
| POST `/imports/{id}/preview` | `ImportMapping` | 200 `ImportPreview`: `plan_id?, row_count, valid_count, duplicate_count, error_count, sample_rows, errors[{row_number, field, code}]` |
| POST `/imports/{id}/commit` | `{plan_id, duplicate_policy: "skip_identical"}` | 200 `ImportResult`: `job_id, imported_count, duplicate_count, committed_at`. 같은 job/plan 재호출은 저장된 결과 |
| GET `/imports/{id}` | UUID | 200 `ImportJob`과 최신 결과(존재 시), 만료 410 |
| GET `/defect-types` | 공통 필터 | 200 `Distribution`에 고정 taxonomy, 한국어명, 검사×유형 빈도와 ROI 및 이상 증거 별도 건수 |
| GET `/analytics` | 공통 필터 | 200 `by_product, by_process, defect_trend, recurrence, volume, review_backlog, ai_human_agreement` |
| GET `/exports/inspections.csv`, `/exports/inspections.xlsx` | 목록과 동일한 필터 | 200 다운로드. 한 검사 한 행, 원본/사람/외부/표시 판정을 별도 열로 제공 |
| GET `/system` | 없음 | 200 `app_version, database{status,revision}, storage{status}, model{status,bundle_id,error?,research_only,deployment_eligible}, limits, timezone`. 앱 상태는 개별 필드, 모델 준비 판정은 기존 `/ready` 참조 |

`InspectionInput`은 `product_code, process_code, inspected_at, source_id?, domain?`을 받는다. 시간에는 offset이 필요하며 코드로 활성 메타데이터를 조회한다. 응답 `InspectionSummary`는 `id, product, process, inspected_at, source_kind, source_id?, ai_judgment?, ai_defect_types[], unknown_anomaly, execution_status?, bundle_id?, external_judgment?, external_defect_type?, human_final_judgment?, human_final_defect_type?, review_status, review_revision, display_judgment, image_available`을 포함한다. `InspectionDetail`은 여기에 `image{width,height,media_type,url}?`, `ai_evidence: InspectionResponse?`, `inference_error?`, `inference_reason_codes`, `inference_elapsed_ms?`, `latest_review?`, `import_origin?`을 추가한다. `Review`는 요청의 최종판정·유형·메모와 `inspection_id, revision, reviewer_id, reviewed_at`을 포함한다. `Metadata`는 `id, code, name, active`이다. 선택 불가 값은 null을 사용한다. `items[]` 내 오류는 모델의 이유 코드를 재사용한다.

공통 필터는 `from` 포함, `to` 제외, `product_code`, `process_code`, `defect_type`, `judgment`(표시 판정), `review_status`, `source_kind`, `ai_judgment`, `final_judgment`(사람의 최종판정), `execution_status`, `bundle_id`이다. `review_status`는 `pending`, `reviewed`, `optional`을 받는다. `defect_type`에서 `unknown_anomaly`와 `unspecified`는 별도 필터다. 화면의 날짜 선택 끝 날은 설정 timezone의 다음 날 자정으로 변환한다. 범위 기본은 표시 timezone의 오늘과 과거 29일, 최대 366일이다. 목록·내보내기 및 같은 범위의 통계는 동일 view를 사용한다. `Page<T>`는 `items, next_cursor`이며 검사 목록은 `(inspected_at DESC,id DESC)` 키셋, 기본 50 / 최대 100개다. 커서는 필터와 정렬에 묶어 검증하고 변동 중 페이지가 전역 snapshot임을 약속하지 않는다. 단일 dashboard/analytics 응답과 한 번의 export는 각각 하나의 DB read snapshot을 사용한다. `summary`는 총/정상/불량/재검토 및 일치/비교 가능 수와 null 가능한 비율을 담는다. `distribution/top_defects`는 유형별 count, `trend`는 날짜별 상태 count를 반환한다. [집계 의미](inspection-database.md#evidence-decisions-and-aggregation)

이미지 제출은 기존 보호층의 슬롯을 획득하고 요청 모양·개수·메타데이터와 제한된 바이트 읽기를 마친 시점에 제출을 기록한다. 실행 작업이 제출을 소유하며 202 이후 브라우저는 상태를 polling한다. 진행은 완료 이미지 수를 사용하며 동시에 하나의 제출만 실제 추론한다. 검증된 이미지에서 모델이 실패하면 해당 원본 descriptor를 내부 공통 결과에 보존해 앱의 실패 기록에 사용한다. 기존 모델 API에서 같은 실패는 현행 HTTP 오류로 투영한다. 작업 재개는 사용자가 선택한다. 업로드 진행은 바이트 진행 또는 진행 중 표시를 사용하며 이를 추론 단계 진행률로 표시하지 않는다.

`X-Request-ID`는 추적용이다. 변경 요청의 `Idempotency-Key`는 공백이 없는 출력 가능 ASCII 최대 128자이며 앱 root와 쓰기 경로 안에서 유일하다. 동일 키·fingerprint는 기존 ID와 상태를 돌려주고, 다른 내용이면 409다. 429를 받았거나 전송 중 응답이 끊기면 같은 키로 재시도할 수 있다. Review 재전송은 기대 revision으로 경합을 막으며, revision 충돌 시 최신 이력을 새로 조회한다.

Model API는 기존 오류 envelope를 유지한다. App API도 `{request_id, error:{code,message}}`와 `X-Request-ID`를 쓰며, 필요한 경우 입력 필드와 코드만 `error.details[]`에 제공한다. 400 요청 형식, 403 외부 접근, 404 식별자/경로, 405 메서드, 408 읽기 시간, 409 키/코드/revision/preview 충돌, 410 만료, 413 용량 또는 export 행 제한, 415 형식, 422 입력 또는 행 오류, 429 busy, 500 내부 오류, 503 DB/모델 미준비 또는 제한된 자원. 진단은 경로, 스택, 파일 원문, 검사 증거를 노출하지 않는다.

### Spreadsheet flow and limits

`ImportMapping`은 `sheet, columns, judgment_values, defect_values, source_namespace, timezone`과 선택적 `product_values, process_values`를 받는다. 선택 매핑은 원본 제품명·공정명이나 코드 별칭을 기존 카탈로그 코드에 연결한다. `columns`는 다섯 공통 필드와 선택적 `source_id`의 0-based 열 인덱스다. CSV는 쉼표로 구분하며 가상 시트 이름은 `CSV`다. 미리보기의 원본 행 번호는 헤더를 1행으로 센다. 외부 판정은 normal/defective에 매핑하고 정상 유형은 비운다. 불량 유형은 대표 5종 또는 명시적 null 매핑을 받는다. offset 없는 일시는 선택 timezone으로 변환하고 모호하거나 존재하지 않는 시각은 거부한다. 날짜를 임의의 현재 시각으로 채우지 않는다. 헤더/코드/스키마 오류와 행 오류를 표시하고 오류가 있으면 새 매핑 또는 파일을 요구한다. 기존 제품·공정과 매핑한다. source namespace는 데이터 공급자를 식별하며 업무 데이터는 AI 실행을 발생시키지 않는다.

초기 예산은 스트리밍 요청/파일 합계 10 MiB, 10,000 데이터 행, 시트 16개, 64열, 시트별 미리보기 20행 및 응답당 오류 100개, 24시간 staging TTL, 원시 텍스트 셀 4 KiB, 내보내기 50,000행이다. 범위를 초과하면 사용자에게 코드와 줄일 범위를 알린다. XLSX는 별도 제한으로 ZIP 엔트리 수 256, 비압축 합계 100 MiB 및 실제 읽기에 같은 한도를 둔다. 파싱된 셀 텍스트는 합계 16 MiB로 제한한다. XLSX read-only 파서와 defusedxml을 사용하고 허위 시트 dimension을 신뢰하지 않는다. 입력은 UTF-8/UTF-8 BOM CSV 및 단일 선택 탭의 `.xlsx`다. 매크로·수식·외부 링크·암호화 문서·이전 `.xls`는 거부한다. 스프레드시트 처리 슬롯은 한 개다. 다른 가져오기 작업이 처리 중이면 `429 import_busy`다. 만료 원본은 백그라운드 정리와 다음 시작 시 제거한다.

CSV는 UTF-8 BOM으로 인용/이스케이프를 적용하고, 신뢰되지 않은 텍스트에서 `= + - @`, 제어문자, 앞 공백이나 유니코드 변종을 통한 수식 시작을 무력화한다. XLSX는 같은 사용자 값을 명시적 문자열 셀로 쓰고 링크나 수식을 생성하지 않는다. 헤더와 다운로드 이름은 서버가 정한다. 이미지 조회는 검사 ID → DB descriptor → 검증된 서비스 소유 파일 순으로 찾으며 경로를 요청에서 받지 않는다. 확장자, 정규 경로와 링크를 검증하고 MIME 고정과 `nosniff`를 적용한다. [스토리지·중복 정책](inspection-database.md#transactions-and-recovery)

### Integrated static serving

`ict serve` exposes the model API. Add `--app-root <absolute-app-root>` for
the application API, then `--frontend-dist <absolute-build-root>` to serve
the Vite build on the same origin and port. The frontend option requires
the application option. Both API modes can start without a frontend build.

The same FastAPI routes serve `/health`, `/ready`, `/v1`, `/api/v1`, and
OpenAPI documentation. Unknown API paths return structured JSON 404.
Registered UI routes accept GET and HEAD and return the entry document with
`Cache-Control: no-cache`. Manifest-listed hashed assets under `/assets`
use `public, max-age=31536000, immutable`. Missing assets and unregistered
UI paths return HTTP 404. API responses and managed inspection images use
`no-store`. The loopback server checks Host, peer, and Origin. Integrated
application mutations under `/api/v1` require the exact server Origin. The
model API retains its existing loopback client contract. See [runtime](runtime.md#step-16-integrated-web-runtime).

### Step 13 requests and responses

The running server publishes the Pydantic contracts at `/openapi.json` and
interactive requests at `/docs`. After creating the `PCB` product and `SMT`
process through their catalog endpoints, save this JSON as `submission.json`
and use your inspection time with an explicit offset.

```json
{"items":[{"product_code":"PCB","process_code":"SMT","inspected_at":"2026-12-02T09:00:00+09:00","source_id":"lot-example"}]}
```

```powershell
curl.exe -i -b $CookieJar -H "Origin: http://127.0.0.1:8000" -H "X-CSRF-Token: $Csrf" -H "Idempotency-Key: inspection-example" -F "details=<submission.json" -F "images=@pcb.jpg" http://127.0.0.1:8000/api/v1/inspection-submissions
```

The `202` response includes `Location` and a submission receipt. Poll
`Location` for the final count and each inspection ID or error. Use the
inspection ID to retrieve evidence and the `image.url` to retrieve the
original. For a review, send this body to
`POST /api/v1/inspections/{id}/reviews`. A later review uses the current
revision as `expected_revision`.

```json
{"expected_revision":0,"final_judgment":"defective","final_defect_type":"short","note":"Inspected the connector joints."}
```

The integrated API requires a server session. For writes, include the matching Origin and CSRF header. The signed-in account supplies the actor identity. [Authentication and permissions](authentication.md)
The service preserves earlier revisions, original AI evidence and external
source values.

For CSV or XLSX, post the file to `/api/v1/imports` with its own
`Idempotency-Key`. Use the returned sheet name and zero-based columns to
preview a mapping. This example maps the product and process names and
normalizes the local timestamp using Asia/Seoul.

```json
{
  "sheet": "CSV",
  "columns": {"product_code":0,"inspected_at":1,"process_code":2,"judgment":3,"defect_type":4,"source_id":5},
  "judgment_values": {"양품":"normal","불량":"defective"},
  "defect_values": {"쇼트":"short","분류불가":null},
  "product_values": {"기판":"PCB"},
  "process_values": {"솔더 검사":"SMT"},
  "source_namespace": "supplier-a",
  "timezone": "Asia/Seoul"
}
```

Post this mapping to `/api/v1/imports/{id}/preview`. The preview contains
row counts, sample mapped values and row errors. When `plan_id` is present,
send it as `{"plan_id":"<returned plan_id>","duplicate_policy":"skip_identical"}`
to `/api/v1/imports/{id}/commit`. Codes and identical rows receive consistent
identities across CSV and XLSX. The commit returns imported and skipped counts.

The browser sends inspections through the persistent Application API. It
reuses a submission key for a manual retry of identical input and respects
the server's Busy `Retry-After` interval. Inspection history and exports
share the applied filter values. The browser omits history pagination
parameters from exports. [Browser workflows](inspection-dashboard.md#step-15-application-workflows)

The export column order is `inspection_id, product_code, inspected_at,
process_code, source_kind, source_id, ai_judgment, ai_defect_types,
unknown_anomaly, execution_status, bundle_id, external_judgment,
external_defect_type, human_final_judgment, human_final_defect_type,
review_status, review_revision, display_judgment, exported_at`. Each file
uses one consistent snapshot and UTC timestamp serialization. AI types are
pipe-delimited. CSV prepends a quote to formula-like strings, and XLSX
writes them as explicit string cells.
