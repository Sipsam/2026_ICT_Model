# Application architecture

React and FastAPI share one origin. The integrated `ict serve` process loads one P0 engine and serves the Vite build, stateless model routes and application routes. The application API manages asynchronous submissions and shares bounded inference admission with the model API. Linux puts Caddy in front of Uvicorn on loopback. [Deployment](linux-mvp-deployment.md) · [API contracts](rest-api.md)

The model Workspace holds the pinned Portable Bundle. A separate AppRoot holds the SQLite database, uploaded originals, staging and the single-process lock. Alembic manages schema changes. The inspection row records identity, origin, product, process and time. The model and ROI rows hold AI evidence. Human reviews append revisioned judgments with authenticated attribution. Imported rows retain their own provenance and may have no image or model evidence.

### Transactions and recovery

Python 3.11에서도 read snapshot과 DDL 경계를 명시적으로 시작하고 연결마다 `PRAGMA foreign_keys=ON`과 busy timeout(기본 5초)을 적용한다. 로컬 디스크에서 WAL을 사용한다. 요청 단위 세션과 짧은 쓰기 트랜잭션을 사용하고, 이미지 추론·파일 복사·워크북 파싱 중에는 DB 쓰기 잠금을 보유하지 않는다. 동일 app root에는 OS 파일 락으로 한 서버만 실행한다. Alembic revision은 명시적 CLI로만 업그레이드하고 이름 있는 제약을 배치 마이그레이션으로 검증한다. 시작 시 revision을 확인한다. 변경 전 SQLite backup API와 원본 파일 집합을 함께 백업하고 복구본에서 `integrity_check`·`foreign_key_check` 및 이미지 해시를 검사한다.

- 추론 슬롯을 예약한 뒤 순서가 있는 파일 SHA-256 및 정규화된 메타데이터로 요청 fingerprint를 만든다. 동일 키·내용이면 기존 제출 상태를 돌려주며 최초 요청만 신규 제출을 생성한다. 항목별 전처리에서 유효한 원본은 서비스 소유 경로에 해시 기반 키로 임시 기록 뒤 같은 볼륨에서 원자 publish한다. 기존 키는 바이트 해시를 검증한다. 디코딩 실패 항목은 제출 결과에만 오류를 남긴다. 검증된 원본에 대한 모델 실패는 이미지와 실행 실패를 저장한다.
- 아이템 단위로 검사·이미지 참조·추론·ROI·진행 상태를 같은 DB 트랜잭션에서 확정한다. 파일 publish를 DB commit보다 먼저 수행해 불완전 참조를 피한다. DB rollback 이후 참조 없는 파일은 별도 점검에서 식별한다. 자동 재추론은 하지 않는다. 서버 재시작 시 단독 락을 획득한 뒤 진행 중 제출을 `interrupted`로 확정하고 완료 아이템과 식별자를 보존한다. 미완료 항목은 사용자 확인 후 새 키로 제출한다.
- 검토는 기대 revision과 최신 revision을 한 쓰기 트랜잭션에서 비교한다. 불일치는 `409`; 변경된 기록을 보고 재입력한다. 새 검토와 감사 이벤트를 같은 commit에 추가한다. 검토를 수정할 때 AI evidence와 외부 제출 필드를 변경하지 않는다.
- 가져오기는 업로드 해시, 탭, 열 인덱스, 값 매핑, timezone과 정규화된 행에 plan ID를 결합한다. `source_namespace + source_id`가 같고 정규화 내용이 같으면 duplicate, 다르면 conflict다. ID가 없는 행은 namespace와 정규화된 5개 공통 필드의 fingerprint로 중복 범위를 정의하고 그 fingerprint를 안정적인 외부 키로 저장한다. 동일 속성의 별개 검사는 원천 ID가 필요하다. preview 후 확정 트랜잭션에서 다시 검사하며 오류·신규 충돌 또는 다른 duplicate 결과는 새 preview를 요구한다. 허용된 행과 감사·결과는 일괄 commit하고 확인 완료 후 staging 원본을 정리한다.

### Evidence, decisions and aggregation

대표 유형과 한국어 표기는 `normal` 정상, `cold_solder` 냉납, `misalignment` 위치이탈, `short` 쇼트, `missing` 부품 누락, `tombstone` 툼스톤이다. `normal`은 판정이며 불량 유형 필드에는 5종 또는 null만 넣는다. AI 유형은 기존 ROI 판정의 알려진 불량 유형 집합으로 제공한다. 여러 ROI가 같은 유형이면 검사당 한 번 센다. Unknown Anomaly는 별도 플래그이며, 연구 평가의 Other Defect 의미를 대표 유형으로 치환하지 않는다. 분류 argmax와 결합 판정 및 보정 점수는 각각 기존 의미를 유지한다.

표시 판정은 최신 사람 판정 → 직접 검사 AI 상태 또는 외부 제출 판정 순이다. 저장 검사에 AI 판정 없이 실행 실패만 있으면 UI 및 집계 상태는 `inference_failed`이며 AI 판정 필드는 null이다. 중단은 제출의 별도 상태이며 아직 검사로 저장되지 않은 항목은 KPI에서 빠진다. AI 원본 판정과 실행 상태는 별도 필드로 남으므로 사후 사람이 정상 판정한 검사에서도 AI 실패/검토 신호를 확인한다. `review_required`와 `inference_failed`는 자동 정상/불량으로 집계하지 않는다. 직접 검사 중 최신 검토가 없는 종료 건은 검토 대기이며, 외부 제출의 검토는 선택이다. P0의 정상 후보는 원래 상태 그대로 기록한다.

대시보드 KPI 정상/불량은 위 표시 판정, 재검토 필요는 미검토 직접 검사 중 AI `review_required` 또는 `inference_failed` 표시 상태인 건수다. 각 KPI의 기준을 표시하며 총 건에는 모든 저장 검사 한 건씩이 포함된다. 검토 경합·재실행이 건수를 부풀리지 않도록 최신 검토만 사용한다. AI·사람 일치율은 **실행 complete인 직접 검사에서 AI와 최신 사람 판정이 둘 다 normal/defective인 쌍**의 binary 일치 / 쌍 수를 표시한다. 표본 수가 0이면 null이다. Excel 기존 판정, AI 실패, review-required는 일치율 대상에서 제외한다.

불량 분포는 표시 판정이 불량인 검사에서 최신 사람 유형 또는 해당 출처의 확인된 유형을 사용해 검사×유형 한 번씩 센다. 여러 유형을 가진 검사는 각 유형에 한 번씩 포함한다. 도넛 분모는 이 유형 발생건의 합이고 중앙에 단위를 표시한다. 유형 미확정과 이상 증거는 별도 건수로 보여 준다. TOP 5는 빈도 내림차순과 고정 taxonomy 순서로 정렬한다. 추이는 선택 timezone의 날짜 버킷(기본 `Asia/Seoul`) 기준이고, 반복 발생은 제품·공정·유형별 같은 범위의 일별 건수, 발생일 수와 최종 발생일로 제공한다. 데이터가 없는 날짜는 0이다. 범위·필터·단위 및 집계 기준 레이블을 화면/내보내기에 표시한다.

### Schema and storage checks

`ict app db upgrade --app-root <absolute-app-root>` creates or upgrades the
database. `ict app db status --app-root <absolute-app-root>` shows the installed
and expected revisions. The first revision is `0001_inspection` and v0.2.0
expects `0002_authentication`. A repeated upgrade preserves records. The schema has named constraints, foreign keys,
indexed lookups and SQLite triggers for append-only evidence, reviews and
audit records. An unversioned legacy database requires a separate conversion
workflow. Restore a verified backup to roll back a migration. Startup checks
the schema revision before loading the model.

Validated image bytes are written to `images/<sha256>.jpg` or
`images/<sha256>.png`. Retrieval checks the stored descriptor and file hash.
The original basename is display metadata. Following a failed DB write or
abrupt shutdown, stop the server and run
`ict app storage-check --app-root <absolute-app-root>` to list missing image
files, unreferenced managed images and incomplete image writes. The check
preserves files. Staging cleanup removes service-generated files when imports
commit or expire. Startup also sweeps unreferenced staging files under the
exclusive root lock.

## Authentication and RBAC

Pass `--app-root` to
enable the integrated API and its mandatory session checks. Public HTTPS
also requires the existing loopback proxy token, exact Host and same-origin
Origin checks. Caddy terminates TLS and replaces the client address header
with the direct peer address. Loopback HTTP uses separate, non-Secure
cookie names. Treat loopback clients and other local services on the same
host as trusted. Running the model API without an application root retains
the existing research API contract and must be kept on an approved local
interface.

## Password, sessions and request protection

New passwords accept 15–128 characters, including spaces within a passphrase.
Argon2id uses random per-password salts with 64 MiB, 3 iterations and one lane.
The service permits two parallel hashing operations and can rehash at login
if configured parameters change. Password input, hashes and raw session
values are excluded from JSON output and audit records.

Sessions use 256-bit opaque random values. SQLite stores SHA-256 digests,
user ID, activity, idle and absolute deadlines, and revocation time. Login
rotates the token and expires the oldest sessions beyond ten per account.
The default idle lifetime is 30 minutes and the default absolute lifetime
is 12 hours. Set `ICT_APP_SESSION_IDLE_SECONDS` and
`ICT_APP_SESSION_ABSOLUTE_SECONDS` in the server environment to configure
these values. Background status and submission polling do not renew idle
time. Cleanup reaps expired and revoked rows at startup and hourly.
Logout revokes the session and clears its cookies. Password, role and
status changes invalidate existing sessions when applicable.

HTTPS cookies are host-only, prefixed with `__Host-`, Secure, HttpOnly,
SameSite=Strict and scoped to `/`. Login and mutation calls require the
exact same-origin Origin and an `X-CSRF-Token` matching the HttpOnly CSRF
cookie. Call `GET /api/v1/auth/csrf` to obtain that separate token. After
login it must also match the digest associated with the server-side session.
Use browser cookies for the session and keep the CSRF value in memory.
Business and authentication responses use `Cache-Control: no-store`.

The single worker tracks five-minute fixed windows. Registration permits
8 requests per peer, 4 per username and 160 globally. Login permits 40 per
peer, 12 per username and 600 globally. Password change and reset each
permit 25 per peer, 8 per subject and 200 globally. IPv6 peers are grouped
by /64. The counters are process-local and clear on restart. Limits return
429 with Retry-After. The service uses the same invalid-credentials response
for incorrect passwords and missing accounts. Account status is disclosed
on login only after password verification. Registration returns conflict
for an existing canonical username.

## Permission inventory

All active accounts in this single organization can read the shared inspection
records. Permission checks run before parsing uploads or allocating inference.

| Capability | Admin | Reviewer | Operator | Viewer |
| --- | --- | --- | --- | --- |
| Read dashboard, history, evidence, image, reviews, analytics, catalogs, submission status, system and model info | Yes | Yes | Yes | Yes |
| Submit inspections or call stateless model inference | Yes | Yes | Yes | |
| Upload, view, preview and commit spreadsheet imports | Yes | | Yes | |
| Save or revise final judgments and export CSV or XLSX | Yes | Yes | | |
| Create or update products and processes, manage users and read the audit log | Yes | | | |

The explicit inventory is enforced by [access.py](../src/ict_pipeline/app/access.py)
and compared against OpenAPI by the authorization regression tests. Public API
routes are `POST /api/v1/auth/register`, `POST /api/v1/auth/login` and
`GET /api/v1/auth/csrf`. The remaining auth routes are `GET /auth/me`,
`POST /auth/logout` and `POST /auth/change-password` under `/api/v1`.
`/health` and anonymous `/ready` provide basic health and readiness.
Anonymous readiness sets `bundle_id` and `error` to null. Use an eligible
signed-in session to read model details from `GET /v1/models`. Public HTTPS disables the interactive
documentation and schema routes. The SPA and allowlisted static assets
are public so users can load the login page.

## Attribution and audit

Alembic revision `0002_authentication` creates the account and session
tables and adds nullable account references to submission, import,
inspection, review and audit records. Existing rows retain their evidence,
review revisions, display labels and audit details. A missing account ID
distinguishes a historical display label from an authenticated user.

The job captures its submitter when the request is accepted. Human reviews
capture the signed-in account ID, its display name at review time and the
previous revision. The review transaction still checks expected revision
and appends the judgment separately from AI evidence. A committed spreadsheet
records both the uploader and the confirmer. Product and process changes,
exports and account operations also record an audit event.

The admin audit screen pages and filters recorded events. It exposes a
structured subset of event metadata. Old review notes, names, arbitrary
audit payloads and authentication material are excluded from audit details.
Audit rows remain in the application database and its backups. They have
no automatic retention schedule, deletion API or tamper-evident signature.

[User guide](inspection-interface.md) · [Initial administrator setup](step17/installation.md#최초-설치와-로그인)
