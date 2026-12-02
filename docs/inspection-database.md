# Inspection database

Revision `0002_authentication` adds account and session tables and nullable authenticated attribution. Earlier evidence, judgments, review revisions and audit rows keep their original values. [Authentication and migration](authentication.md#attribution-and-audit)

## V2 Application schema

Step 13 구현은 Step 11 스키마를 따른다. SQLite DB는 `<app-root>/db/inspection.sqlite3`, 원본은 `<app-root>/images/`, 가져오기 임시 파일은 `<app-root>/staging/`에 둔다. 이 root는 모델 Workspace, 보호 데이터, 빌드 root, Git checkout과 분리한다. 파일 바이너리는 DB 밖에 둔다. [통합 구조](application-design.md) · [Application API](rest-api.md#v2-application-api-design)

### Tables and keys

ID는 UUID 문자열, 시각은 UTC RFC 3339 고정 소수 6자리 TEXT로 저장하며 입력에는 offset을 요구한다. 아래 표에서 `?`는 nullable이고 그 외 필드는 필수다. JSON은 버전이 지정된 구조를 Pydantic으로 검증해 TEXT로 저장한다. FK는 삭제 제한이 기본이다. enum과 Boolean, 출처별 필수/금지 조합은 CHECK로 보호한다. 제품·공정 코드는 ASCII 대문자·숫자·`._-` 최대 64자이며 외부 식별자는 trim/NFC를 적용한 최대 128자, 제어문자는 금지한다. 코드 조회·중복 확인 전에 같은 정규화 규칙을 적용하고 생성 후 코드는 고정한다.

| 테이블 | 열과 무결성 |
| --- | --- |
| `product` | `id PK, code UNIQUE, name, active, created_at, updated_at` |
| `inspection_process` | `id PK, code UNIQUE, name, active, created_at, updated_at` |
| `inspection` | `id PK, product_id FK, process_id FK, inspected_at, created_at, source_kind, source_namespace?, source_id?, external_judgment?, external_defect_type?, import_job_id?, submission_id?, submission_index?`. `source_kind`는 `direct_image/spreadsheet`. 직접 검사는 submission 참조와 순번을 갖고 외부 판정 및 import 출처는 null이다. 외부 행은 import job, namespace 및 정규화된 제출 판정을 갖는다. `UNIQUE(submission_id, submission_index)`, 외부 ID가 있는 행의 `UNIQUE(source_namespace, source_id)` 부분 인덱스 |
| `inspection_image` | `inspection_id PK/FK, storage_key, sha256, original_filename?, byte_size, width, height, media_type`. 크기는 양수, MIME은 검증된 JPEG/PNG. 동일 content key를 여러 검사에서 참조 가능 |
| `model_inference` | `inspection_id PK/FK, bundle_id, request_id, execution_status, ai_judgment?, reason_codes_json, evidence_version?, evidence_json?, error_code?, started_at, completed_at, elapsed_ms`. `complete/incomplete/failed`; engine 응답이 있으면 `state`, `execution`, 전체 정규화 evidence를 함께 보존. 유효 이미지의 hard failure에서 structured verdict가 없으면 판정은 null이며 실패 코드 기록. 진행/중단은 submission 상태로 관리. 종료 행과 evidence는 불변 |
| `inspection_region` | `inspection_id FK(model_inference), roi_id, x1, y1, x2, y2, known_defect_type?, unknown_anomaly`, 복합 PK `(inspection_id, roi_id)`. 원본 좌표의 유한값과 양의 면적을 검사하고 이미지 경계 내로 검증. 점수 및 원인 세부는 원본 evidence에서 조회. 이 테이블은 확정된 응답에서만 생성하는 검색 projection |
| `human_review` | `inspection_id FK, revision, reviewer_id, final_judgment, final_defect_type?, note, reviewed_at`, 복합 PK `(inspection_id, revision)` 및 `revision >= 1`. Append-only. 최상위 revision이 최신 최종판정. 정상은 유형 null, 불량은 대표 5종 또는 유형 미확정(null). 유형 미확정 또는 AI/외부 판정 수정에는 사유 필수 |
| `inspection_submission` | `id PK, idempotency_key UNIQUE, request_sha256, state, item_count, completed_count, created_at, updated_at, result_json`. 단건·배치 재시도 및 진행 상태. `running/completed/interrupted` 상태 및 카운터 범위 CHECK |
| `import_job` | `id PK, idempotency_key UNIQUE, upload_sha256, format, storage_key?, status, source_namespace?, mapping_json?, plan_sha256?, created_at, expires_at, committed_at?, summary_json?, sheets_json`. `uploaded/previewed/committed/expired`. 원본은 제한된 staging에만 저장 |
| `import_record` | `job_id FK, row_number, normalized_sha256, inspection_id FK, outcome, error_code?, original_json`, 복합 PK `(job_id, row_number)`. 확정 시 `imported/duplicate` 결과를 기록하고 `inspection_id`로 원본 또는 기존 행을 연결. 미리보기 오류는 확정 전 응답으로 제공 |
| `audit_event` | `id PK, actor_id, action, entity_kind, entity_id, created_at, request_id, details_json`. 검토 추가, 메타데이터 변경, 가져오기 확정 기록을 해당 트랜잭션에 append. 상세에는 식별자·revision 등 필요한 변경 요약만 저장 |

검사 시간 인덱스는 `(inspected_at, id)`, 제품·공정별은 `(product_id, inspected_at, id)` 및 `(process_id, inspected_at, id)`를 둔다. 추가 조회 인덱스는 `model_inference(ai_judgment, inspection_id)`, `inspection_region(known_defect_type, inspection_id)`, `human_review(final_judgment, final_defect_type, inspection_id)`, `audit_event(entity_kind, entity_id, created_at)`와 조회에 쓰는 FK에 둔다. 집계와 필터는 최신 검토를 join하는 공통 조회를 사용한다. SQLite에서 최근 검사 순서와 기간 조건을 인덱스로 처리한다.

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

### Step 13 migration and storage checks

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

## Historical database reference

This page records historical research and commands. Use the original checkout to reproduce legacy CLI or API workflows. [Historical source and guide](https://github.com/Sipsam/2026_ICT_Model/blob/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/inspection-database.md)

Set `ICT_API_CONFIG` to a JSON settings file and use the same file for the API and `ict history`. Paths are relative to the working directory. A minimal SQLite settings file is:

```json
{
  "storage_backend": "sqlite",
  "storage_root": "outputs/inspection-api",
  "database_name": "inspections.sqlite3",
  "retention_seconds": null
}
```

The file backend is the default for existing configurations. Both backends support history and statistics. The file backend scans JSON records, while SQLite uses indexes for time, status, mode, detector family, model ID, and defect class. Keep SQLite on a local disk in a private writable directory separate from source data and the model root. `database_name` is a single `.sqlite3` filename. Allow SQLite to manage its `-wal` and `-shm` sidecars. Use filesystem permissions to protect the database, its sidecars, and exports.

## Records and schema upgrades

Each inspection has an insert-only UUID key and a UTC creation timestamp with microsecond precision. The JSON payload carries both version 1 record envelopes, checkpoint and run fingerprints, model provenance, optional source and sensor identifiers, and the result. Detection rows preserve class IDs and names, source category IDs, confidence, and original-image bounds. Writes of the record and all its detections commit together. The storage layer works independently of detector initialization.

SQLite uses a separate application ID and `PRAGMA user_version`. Database schema version 1 creates the record and detection tables. Version 2 adds query indexes. Read/write open checks the identity and layout, then applies supported upgrades in one transaction. Unsupported versions and inconsistent schemas fail to open. Read-only history commands can read version 1 or 2 without applying upgrades. Back up the database before upgrading the application.

Each operation opens its own connection and enables foreign keys. The writable store uses WAL and waits up to five seconds by default for a lock. An operation that cannot acquire its lock fails and can be retried. List counts and rows come from the same SQLite read transaction. List, detail, and export validate the stored record they return. Statistics use the indexed columns and detection rows written by the same transactions. Keep database changes under the repository's control and use SQLite integrity and foreign-key checks when investigating storage problems.

The API stores sanitized source identifiers and checkpoint fingerprints. Use non-sensitive values for identifiers and optional metadata. Source images, checkpoint files, unprocessed sensor readings, and machine paths are unnecessary for the database record.

Input streams use stable UUIDs in the existing insert-only key. Restarting an unchanged replay can reuse a retained record even while retention hides it from history. An explicitly purged record no longer provides evidence for deduplication. [Replay recovery](input-streaming.md#queue-recovery-and-status)

Product inspection records store the version 1 `multimodal` block in the existing
record JSON. SQLite needs no migration. The modality filter reads submitted
evidence from JSON. A legacy record with an image descriptor matches image mode.
The detection table continues to store only spatial detections. Production
statistics exclude simulated, untrained, and unavailable product records.

## Browse and export

See the [API filter and response contracts](https://github.com/Sipsam/2026_ICT_Model/blob/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/rest-api.md#history-filters-and-statistics) for the full filter list. The CLI takes shared filters before the subcommand.

```text
ict history --mode real --model-id line-3 list --limit 50 --offset 0
ict history --modality paired list --limit 50
ict history --mode mock --defect-class cold_solder --order oldest export outputs/mock-history --format csv
ict history --created-from 2026-01-01T00:00:00Z export outputs/january-history --format json
```

`list` emits a JSON page on stdout. `export` writes every matching visible record into a fresh directory and prints the export path. JSON exports contain `schema_version: 1` and `items`. CSV contains one inspection per row with the full versioned record in a JSON cell. A full SQLite export holds one read snapshot, so concurrent writers can continue and the WAL can grow until the export finishes. With the file backend, files published during a scan may appear in that operation.

## Import existing JSON records

Point `ICT_API_CONFIG` at the SQLite destination. If replacing an active file-backed service, complete a final import after stopping file writes, then start the service with the SQLite settings. Use the existing file repository directory as the source. Its published files have lowercase UUID hex names followed by `.json`.

```text
ict history import-files outputs/legacy-inspections --dry-run
ict history import-files outputs/legacy-inspections --apply
```

The default is a dry run. It validates both version fields, record identity, and contents, checks duplicate IDs against any existing destination, and reports prospective inserts. A preview with an absent database leaves it absent. SQLite may create transient WAL sidecars when reading an existing database.

`--apply` commits one valid new record at a time. The command can restart after interruption. An identical UUID and normalized record counts as a duplicate. A UUID with different content is reported as an ID conflict and the destination record takes precedence. Invalid files and conflicts are reported by UUID and result in exit status 1, while valid records still import. Source files remain in place, including records hidden by the source retention policy. The destination applies its own retention policy based on each original creation timestamp. Standalone `ict inspect` reports use a different envelope and remain local report artifacts.

## Retention

Set `retention_seconds` to a positive number of seconds to hide records once their age reaches the configured duration. The policy applies to both backends, including retrieval by ID, history, exports, and statistics. A null value makes records visible indefinitely. Retention is evaluated at read time, so increasing the duration can reveal records that still exist.

```text
ict history purge
ict history purge --approve-purge
```

Use `purge` to preview the affected SQLite database and its expired row count. `--approve-purge` authorizes deletion of expired inspection rows and their detection rows under the current policy. The count can change as new rows expire between preview and deletion. There is no automatic purge. Source records, images, and checkpoints stay in place. Deleting rows frees pages for SQLite to reuse. It does not guarantee file shrinkage or erase historical copies from backups.

## Backup and restore

Use SQLite's online backup API for a consistent snapshot of a live database. Copying only the live main file can miss committed WAL entries. Store the backup in a separate private location. This example reserves a fresh destination, copies the snapshot, and checks it. Keep completed backups only after both checks succeed.

```python
import sqlite3
from contextlib import closing
from pathlib import Path

source = Path("outputs/inspection-api/inspections.sqlite3").resolve(strict=True)
backup = Path("outputs/inspection-backups/history-001.sqlite3")
backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
backup.touch(mode=0o600, exist_ok=False)

with (
    closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as live,
    closing(sqlite3.connect(backup)) as snapshot,
):
    live.backup(snapshot)
    if snapshot.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise RuntimeError("Backup failed SQLite integrity_check.")
    if snapshot.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RuntimeError("Backup failed SQLite foreign_key_check.")
```

To restore, stop writers, copy a verified backup into a fresh private storage root, and set `storage_root` and `database_name` to the restored location. Start the service to verify database compatibility. Check known inspection IDs and counts using the intended retention settings before resuming submissions. Keep the original database intact until restoration is verified. Back up file-backed stores by copying their published JSON records, preferably after pausing writes for a consistent set.
