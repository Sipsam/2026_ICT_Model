# Artifact management

Treat the entire local `outputs/final/` tree as a read-only research archive.
Keep both compressed and extracted artifacts outside Git. Use a different
destination for generated figures, test outputs and analysis runs. The final
report cites preserved receipts and publishes aggregate values.
[Final research report](final-report.md)

## V2 Portable Inference Bundle design

Step 11 설계. 원본 Research Bundle `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`는 Workspace 참조형 schema 1이다. 모델은 RF-DETR Large 512(best), ConvNeXt V2-Tiny(best), Sharded PatchCore(last)다. 보고된 원본 검증 입력은 약 12.86 GB, 최종 체크포인트 세 개는 약 1.88 GB다. 이는 계획치이며 Step 12에서 실제 byte inventory와 추가 자산을 측정한다. 기존 dataset/ROI binding, cohort, Run, calibration, policy 및 engine-code 검증, 기존 CLI와 ID는 보존한다. 검증 대상 engine 파일의 기존 digest를 변경하는 수정은 Step 12에서 회귀를 해결할 때까지 수용하지 않는다. [Research delivery와 기존 SHA-256 pins](gpu-training-pilot.md#v2-step-10-research-delivery)

### Research verification and portable startup

1. **연구 원본 검증.** Exporter는 권한이 있는 원본 Workspace에서 독립 pin을 사용해 기존 `verify_bundle` 전체를 실행한다. artifact projection에 필요한 정확한 참조와 바이트를 검증 결과에서 추출한다. 출처의 Run 계약·체크포인트, input/score/class order, detector-generated ROI와 calibration 매칭, P0 operating policy 및 fusion이 일치해야 한다. Frozen 문서·데이터·weight는 읽기 전용이다.
2. **추론 패키지 작성.** 별도 `outputs/portable-bundles/<portable_id>/portable.json`에 엄격한 `kind: "ict-portable-inference"`, `schema_version: 1`을 사용한다. `portable_id`는 본인 필드를 제외한 canonical JSON의 SHA-256으로 계산한다. 내장 research verification receipt는 원본 bundle ID, manifest digest, dataset·protocol·population·exposure fingerprints, 검증 코드 identity, 검증 일시와 결과를 기록한다. Receipt hash를 포함한 portable ID는 운영자에게 패키지와 별개 경로로 전달한다. 영수증은 export 시점의 통과 기록이며 portable 부팅 시 원본 연구 데이터셋을 재검증했다는 의미가 아니다.
3. **부팅 검증.** 기존 `ict bundle verify/info`와 `ict serve --bundle`에 경로와 kind에 따른 명시적인 분기를 설계한다. Portable serve/verify는 외부에서 확보한 `--expected-bundle-id`를 요구한다. resource profile과 허용 runtime 일치, manifest schema 및 digest, 엔진/loader 코드, 전체 파일 inventory·크기·SHA-256 및 component binding을 검증한 뒤에만 predictor를 생성한다. 원본 연구 검증을 통과해야 하는 경로에서는 계속 원본 verifier만 사용한다. Bundle 형태가 충돌하거나 식별이 애매하면 실패한다.

| Manifest 부분 | 필수 내용 |
| --- | --- |
| `source` | 연구 ID, manifest digest, 위 검증 영수증 및 Run/protocol identities. 외부 전달물에는 절대 경로나 샘플 원문을 포함하지 않는다 |
| `engine` | 엔진/portable adapter 계약 및 코드 SHA-256, 입력 decode, 원본 좌표/resize/crop/정규화, capture floor·cap과 class order |
| `components` | 각 registry ID, task, config, architecture/encoder, 선택 checkpoint 역할·형식·크기·hash, source Run hash/contract fingerprint, training library/build 값, score와 preprocessing 계약 |
| `calibration_and_policy` | 기존 파생 artifact 원본 또는 정규화된 실행 projection, 각각 원본 fingerprint와 변환 identity, ROI-binding 및 profile/fusion identity. P0 threshold, 도메인·coverage 및 미확인 이상 규칙을 재검증 |
| `files` | 파일마다 역할, 패키지 상대경로, byte length, SHA-256. checkpoint 3개, 실행용 설정과 calibration/policy, 필요한 경우 독립 pin된 초기화 자산 및 metadata. 필수·옵션 inventory와 허용 형식을 스키마로 고정 |
| `runtime_profiles` | 타깃 OS/arch, Python, backend와 연산 라이브러리 정확한 버전, Torch·Vision 로컬 빌드 태그 조합, precision/device, 검증 증거 ID 및 허용 여부 |
| `eligibility` | `research_only=true`, `deployment_eligible=false`, `redistribution_verified=false`; 기존 source/backend 라이선스 참조 |

파일 검증은 패키지 root와 상대 경로를 제한해 절대 경로, traversal, 중복 정규 경로, symlink/junction 및 비정규 파일을 거부한다. 독립 pin과 승인된 공급 경로가 checkpoint 신뢰의 기준이다. 기존 format·checkpoint 구조·계약 fingerprint 검사와 안전한 역직렬화 경로를 유지한다. 검증되지 않은 raw checkpoint를 deserialization으로 넘기지 않는다. 로더는 immutable private root를 사용하고 검증 후 파일 변경을 막거나 개방한 동일 객체의 검증을 계승한다. staging에서 전체 검증 후 동일 볼륨에 publish하며, 기존 ID의 내용을 덮어쓰지 않는다. 외부 checkpoint, cache 및 network를 참조하지 않는지 확인한다. Raw 이미지, RGB 학습 crop, 원본 dataset, 전체 학습 run 및 평가별 prediction 로그는 실행 패키지에서 제외한다.

현재 `VisualInspector.from_verified`는 연구용 검증 tuple과 각 Run의 `load_predictor`를 사용한다. Step 12에서는 Portable 전용 검증 결과를 타입으로 구분하고 동일 registry model과 동일 전처리/스코어·정책 구현으로 predictor 세트를 조립한다. PatchCore의 sharded memory bank, coreset 및 이웃 설정은 checkpoint 계약과 일치해야 한다. 추론용 projection은 기존 엔진의 `VisualInspector`에 전달하며 점수나 fusion 계산을 별도로 만들지 않는다. 온전한 연구 Run을 가장한 가짜 `run.json`이나 training library 값 수정으로 기존 equality 검사를 통과시키지 않는다. 출력 provenance는 source 연구 ID와 실제 실행 portable ID, 실제 runtime, profile/fusion identity를 구분한다. HTTP `bundle_id`는 활성 manifest ID이며 기존 연구 모드에서는 연구 ID다.

### Runtime compatibility acceptance

Linux 연구 기준은 PyTorch `2.9.1+cu126` / TorchVision `0.24.1+cu126`이다. Windows에서 확인된 wheel은 `2.9.1+cpu` / `0.24.1+cpu`다. 기존 detection·ROI classification·anomaly 로더는 source library/runtime 계약에 대해 정확한 버전을 검사한다. Portable에서 허용할 wheel 완화는 대상별 명시적 호환성 profile에서만 다룬다. 허용하지 않은 버전, CPU/CUDA 혼용 pair, 잘못된 연산자나 driver의 경우 시작을 거부한다. [PyTorch v2.9.1 wheel matrix](https://pytorch.org/get-started/previous-versions/#v291)

| 검증 타깃 | 확인 |
| --- | --- |
| Linux RTX A5000, FP32, cu126 기준 | 기존 연구 모드와 같은 호스트에서 portable 초기화와 출력 비교. GPU 사용은 사전 승인된 추론 범위에 한정 |
| Windows x64 CPU, FP32 | clean Python 3.11 CPU 환경에서 세 checkpoint 로드, torchvision 연산자, 동일 preprocess·기하·evidence·판정 비교 |
| Linux x64 CPU, FP32 | 추가 지원을 선언할 때 동일 CPU 검증 적용 |

검증 대상별로 Python/OS/driver/휠 tag·패키지 잠금·엔진·manifest·입력 해시를 기록한다. 빈 모델 cache, 네트워크 차단, 학습 데이터 없는 root에서 startup → readiness → single/batch → shutdown을 검증한다. 작은 합성 JPEG/PNG, 정책 경계 fixture 및 승인된 비-Test 개발 샘플을 사용한다. 재현 가능한 reference 출력과 비교할 때 class order, ROI 식별·개수, 상태·reason·threshold branch 및 연구 플래그는 일치해야 한다. 좌표/점수/보정값은 기준 환경에서 반복성을 측정한 뒤 사전에 확정한 필드별 오차 한계로 비교하고 판정 경계 차이는 실패로 기록한다. 시간을 제외한 차이를 보고하고 불일치 프로필은 allowlist에 넣지 않는다. 시작 시간, 이미지별 p50/p95, peak RSS/VRAM, artifact 및 필요 여유 공간을 함께 기록한다. 변조, 누락, 잘못된 종류/기기, 초과 자원, 실패 시 readiness도 확인한다. 검증별 증거가 확보된 뒤 해당 타깃만 지원 대상으로 표기한다.

배포 경로는 승인된 비공개 전달을 전제로 한다. 코드 clone과 모델 준비를 구분하며 공개 재배포 권한을 새로 부여하지 않는다. [설치와 운영](application-design.md#기술-스택과-설치)

## What filled the Windows temporary drive

The reported audit found about 4.6 GiB free on a 292 GiB C: volume, with about 31.6 GiB in pytest temporary directories and another 9.8 GiB in ICT integration and E2E directories. Individual RT-DETR checkpoints were about 302 MiB. The current audit found no matching historical pytest or ICT directories under the Windows account's `TEMP`. The original inventory is user-reported and the earlier directories could not be attributed to specific tests from their files.

- The former pytest configuration used pytest's defaults. Its numbered `pytest-of-<user>/pytest-N` layout keeps the most recent three sessions under its default `all` policy. Each retained session can be gigabytes. Active and recently interrupted sessions, separate users and roots, and manually supplied `--basetemp` locations have separate lifetimes. A stock pytest invocation clears an existing explicit `--basetemp` at startup. [pytest temporary directory documentation](https://docs.pytest.org/en/stable/how-to/tmp_path.html)
- Standalone tiny training, interrupted resume, the real detector DAG, and synthetic fine-tuning each run YOLO, Faster R-CNN, and RT-DETR when their extras are present. The shared test profile used `save_period: 1` even where a test only needed best and last. The interruption test kept two model runs and a private pair of resume input copies. The DAG kept recovery weights and another published pair, plus YOLO's private dataset copy. Mocked training tests already used small placeholder files.
- Repository tests originally used function-scoped `tmp_path`. No existing test called `tmp_path_factory` directly. Factory-created shared paths now have session lifetime, and the regression suite exercises both scopes. Real SMT smoke runs intentionally write to `ICT_REAL_SMOKE_OUTPUT`, which holds persistent experiment results outside pytest's lifecycle.
- The runtime executor stores job state and working outputs in its configured target workspace. Pipeline `work/`, `recovery/`, and `artifacts/` support retries and reproducibility. The report exporter uses a unique directory under its explicit output root. Extraction, integrity reports, pretrained weight staging, evaluation scratch, and runtime snapshot staging use scoped temporary directories or sibling temporary files. A process kill can bypass their cleanup. The historical manual ICT integration and E2E directories have no registration in the repository and are outside the cleanup interface.

## Test directories

On PowerShell, start with the lightweight suite and choose a parent directory on a volume that can hold the largest synthetic model test.

```powershell
$env:ICT_TEST_ARTIFACT_ROOT = 'D:\ict-test-storage'
python -m pytest -m "not cpu_backend and not real_data_smoke"
python -m pytest tests/test_training.py tests/test_e2e.py -m cpu_backend --ict-artifact-summary
```

Run the second command after authorizing tiny CPU fixture training. It performs one- and two-epoch training on synthetic images, verifies real checkpoint deserialization and periodic snapshot bytes, interrupts and resumes training, and exercises publication and cache reuse through the DAG. Packages must already be available. The `cpu_backend` marker also covers the synthetic fine-tuning cases in `tests/test_pretrained.py`. A plain `pytest` still includes these tests when the backend packages are installed.

Pytest chooses the artifact parent from `--ict-artifact-root=PATH`, `--basetemp`, `ICT_TEST_ARTIFACT_ROOT`, `PYTEST_DEBUG_TEMPROOT`, or the OS temporary directory, in that order. The default parent on POSIX is an account-specific subdirectory of the shared temporary directory. Under this repository's test configuration, `--basetemp` is a parent and keeps its existing contents. Use the equals form of the custom flag when omitting test paths so pytest can discover the repository configuration. Every invocation gets a fresh child under `ict-test-artifacts-v1/sessions/`. The session owns its pytest fixtures and Python scratch directory, including subprocesses that honor `TEMP`, `TMP`, or `TMPDIR`. Tests also use the repository's ordinary lightweight `.pytest_cache` for pytest bookkeeping. Managed sessions currently use one pytest process and reject xdist parallel workers. Separate pytest invocations get separate leases.

| Outcome | Retention |
| --- | --- |
| Completed fixture | Delete its `tmp_path` after teardown. |
| Successful session | Delete its session-scoped fixture and scratch files. |
| Failed or gracefully interrupted session | Delete its disposable files by default. With `--ict-keep-failed`, keep failed fixtures and session scratch. |
| Process killed or cleanup blocked by an active job or file handle | Keep the registered directory for inspection. The OS releases the process lease. The preview identifies an abandoned running session as interrupted after the lock is released. |

`ICT_TEST_SESSION_LIMIT` defaults to eight concurrent or retained sessions per parent. It bounds session accumulation after repeated kills. When the limit is reached, a new invocation reports how to inspect retained sessions. Use a private local filesystem directory for managed storage. A single invocation's size still depends on its tests and filesystem capacity. `--ict-artifact-summary` reports per-fixture logical file bytes, bytes counted once per file identity, and checkpoint counts and logical bytes. Filesystem allocation blocks, compression, and other processes are outside that measurement.

## Training storage and persistent runs

Use `ict train --runs-dir PATH` for standalone model artifacts. Integrated runs are stored under the selected workspace's `runs/` directory, and runtime jobs use their target workspace. To move YOLO's writable copy and label caches, set `ICT_TRAIN_CACHE_ROOT` on the training host. A relative value resolves against the training workspace. Local execution inherits the environment. SSH reads target configuration, and containers use paths available to the worker. Standalone examples use PowerShell.

```powershell
$env:ICT_TRAIN_CACHE_ROOT = 'D:\ict-training-scratch'
ict train --model yolo --dataset 'D:\datasets\detection' --runs-dir 'D:\ict-runs' --dry-run
```

YOLO copies the images and labels because its decoder can repair JPEGs in place. An external cache uses a new private directory which is released at normal exit. A hard-killed training worker may leave that external scratch directory behind. Inspect it with the owning run stopped and obtain approval for the exact path before removing it manually. Without an external cache, the private copy remains in the original run. Dataset inputs, weights, and previous runs are treated as read-only.

The preflight compares measured free bytes with an estimate on each involved filesystem. It counts the YOLO input files and available resume or initialization files by measured byte size. It uses planning allowances of 64 MiB per YOLO checkpoint, 320 MiB per Faster R-CNN checkpoint, and 512 MiB per RT-DETR checkpoint. It budgets for best, last, staging, configured periodic saves, DAG publication, YOLO cache metadata, and a 64 MiB reserve. It assumes checkpoints consume separate space even when hard links are available. The estimate is deliberately conservative and concurrent writers can still consume available space.

`ict train --dry-run` prints storage estimates with the model scope. `ict runtime preflight` reports storage readiness separately from device readiness and exits unsuccessfully when either check fails. Docker previews use the host space for the mounted job output. Training checks the actual destination volumes again inside the worker.

Controlled YOLO profiles stage lossless Train PNGs in the same private cache and budget for each oversampled occurrence. The `ict training-data` commands publish imbalance reports, augmentation previews, and pending experiment profiles into fresh output directories. [Training optimization artifacts](training-optimization.md)

Training checks storage during progress and before epoch checkpoint writes. Files are serialized and snapshots are staged before replacing prior checkpoint names. An interrupted publish still has to pass fingerprint validation before recovery. YOLO retains the native checkpoint format and optimizer state. Its pinned writer serializes once and writes both temporary names on a best epoch. After serialization the final names can share an inode. Faster R-CNN and RT-DETR serialize one file per epoch and stage identical best or periodic files from it. The adapters replace names atomically, so later updates to last leave earlier epochs intact. On filesystems where hard links are unavailable, each snapshot gets a copy. Treat checkpoint files as immutable. To edit or transfer a checkpoint independently, first make a separate copy.

DAG publication keeps a separate copy from recovery storage. Best and last in the published attempt can share storage when fingerprints match. Resume uses a private verified input copy within the new run and removes that temporary staging directory at normal exit. Recovery roots, periodic checkpoints requested in a training profile, published reports, and opt-in SMT experiment outputs remain persistent.

## Prepared evaluation artifacts

Architecture D evaluation writes a new attempt under Workspace `outputs/evaluation/prepared/<UUID>/` by default. A completed `evaluation.json` is the publication marker. It records the training Run and checkpoint fingerprints, PreparedDataset identity, population, protocol, prediction reference, metrics and errors. The attempt uses a RunStore lock and publishes the report atomically. Readers use only completed reports for postprocessing. Caught failures publish a failed or interrupted attempt record. If the process is killed before publication, the directory has no usable completed report.

Pinned Development Protocol runs retain the shared identity and observed loader populations in `run.json` under `contract.development`. Evaluation reports retain that source exposure and the evaluated role's population and group fingerprints. The derived calibration and policy artifacts retain their protocol identity and source evaluation fingerprints. Keep each model's Run, cohort and role evidence with its checkpoint and downstream artifacts.

Fresh attempts write one JSON Lines prediction record per sample to `predictions.jsonl`. A reused report refers to the original file, so retain the original attempt while dependent reports, calibration, or policy artifacts are in use. The file is keyed by SHA-256 and the report records its expected row count. The report, `calibration.json`, and `policy.json` carry a SHA-256 over the canonical JSON payload excluding the fingerprint field. Keep these artifacts local or in controlled storage because they contain sample IDs, original image references and derived scores. The fingerprint detects modification and supports reproducibility. Checkpoint trust requires a trusted local Run and an independently retained checkpoint pin.

Commands, comparison requirements and role restrictions are documented in [V2 independent evaluation and calibration](models.md#v2-independent-evaluation-and-calibration).

Composition studies publish a frozen `protocol.json` before collecting Selection predictions. The per-model cache under `cache/` binds each complete artifact to its source population, predictor scores, settings and runtime. ROI rows additionally depend on the detector prediction fingerprint, source image and crop geometry. Matching, runtime, shortlist, calibration, policy and final reports remain in the study output directory. The final research bundle references its verified checkpoints and derived artifacts in the same Workspace. Keep these references available when moving the bundle. See [V2 end-to-end composition evaluation](models.md#v2-end-to-end-composition-evaluation).

## Preview and exact-target cleanup

```powershell
ict clean --dry-run --root 'D:\ict-test-storage'
ict clean --root 'D:\ict-test-storage' --older-than-hours 0
ict clean --root 'D:\ict-test-storage' --older-than-hours 0 --delete <exact-session-id> --confirm
```

Omit `--root` when `ICT_TEST_ARTIFACT_ROOT` already selects the parent. The preview is the default. It shows the registered session path, recorded owner, state, logical byte size when accessible, and eligibility. The default age threshold is 24 hours. Inspect the listed path before providing its ID and explicit confirmation. A deletion rechecks registration, owner, age, session lease, and nested ICT job locks. It refuses unrecognized directories and junctions. It only removes the explicitly selected session in managed pytest storage.

Historical unmanaged pytest directories require separate review. First close the pytest sessions or custom jobs that could own them. Use File Explorer or a read-only directory listing to identify and measure individual `pytest-N` or manually created integration folders. Check ownership, file dates, and whether each directory holds weights or experiment results worth preserving. Obtain approval for the exact inactive directory before deleting any historical files. There is no wildcard or historical import mode in `ict clean`.

## Windows measurements

The current read-only baseline measured 76,569,264,128 free bytes on C: and 172,358,275,072 on D:. The initial inventory of the historical name patterns in `TEMP` found no directories. The persistent `outputs/smt-smoke-results` tree contained six checkpoint names per model, with logical checkpoint sizes of 10,454,563 bytes each for YOLO, 204,125,271 for Faster R-CNN, and 151,922,561 for RT-DETR. These are frozen-backbone smoke results and have different optimizer state sizes from scratch fixture checkpoints.

One approved backend run on D: measured the following after each test returned and before its fixture was removed. File identity bytes count a hard-linked file once per fixture. The approximate legacy checkpoint counts come from the previous save settings and copy paths. No legacy backend rerun was performed.

| Test | Model | Legacy checkpoint count (estimated) | Checkpoint count | Checkpoint logical MiB | All fixture logical MiB | File identity MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One-epoch training and reload | YOLO | 3 | 3 | 45.8 | 45.9 | 15.3 |
| One-epoch training and reload | Faster R-CNN | 3 | 3 | 652.4 | 652.4 | 217.5 |
| One-epoch training and reload | RT-DETR | 3 | 3 | 907.1 | 907.1 | 302.4 |
| Interrupted two-epoch resume | YOLO | 8 | 4 | 61.1 | 61.1 | 30.6 |
| Interrupted two-epoch resume | Faster R-CNN | 8 | 4 | 869.9 | 869.9 | 435.0 |
| Interrupted two-epoch resume | RT-DETR | 8 | 4 | 1209.4 | 1209.4 | 604.7 |
| Detector DAG | YOLO | 5 | 4 | 61.1 | 61.3 | 30.8 |
| Detector DAG | Faster R-CNN | 5 | 4 | 869.9 | 870.2 | 435.2 |
| Detector DAG | RT-DETR | 5 | 4 | 1209.4 | 1209.7 | 605.0 |

The largest observed single fixture contained 634,374,183 bytes counted by file identity. The nine fixtures totaled 6,173,010,803 logical bytes and 2,806,466,297 bytes by file identity when added across tests. The sums describe separate fixtures at teardown. They exclude transient writes and are not peak disk usage.

Applying the old copy counts to the measured checkpoint sizes yields an estimated 8.36 GiB of checkpoint files per nine-case session before cleanup. The revised session's fixtures totaled 2.61 GiB by file identity before per-test cleanup and retained zero fixture bytes at exit. The older size is an estimate. The synthetic fine-tuning cases were outside this measurement.

| Volume | Free bytes immediately before the CPU run | Free bytes immediately after |
| --- | ---: | ---: |
| C: | 81,842,438,144 | 82,680,451,072 |
| D: | 170,166,611,968 | 169,390,039,040 |

Other activity, including a concurrent lightweight pytest session on D:, affected those volume readings. When both sessions finished, the managed sessions directory had zero entries. No existing temporary folders, datasets, weights, or experiment outputs were removed.

The final read-only check measured 84,303,159,296 free bytes on C: and 167,743,520,768 on D:. It also found one registered interrupted session from a later cancelled follow-up check. The preview reported 11,591 logical payload bytes. That session was left in place.

## Verification on Windows

Commands below used the existing repository virtual environment and the same D: artifact parent as the measured run.

| Check | Result |
| --- | --- |
| `python -m pytest -q tests/test_training.py tests/test_e2e.py -m cpu_backend --ict-artifact-summary` | **Passed**. Nine real CPU cases passed in 207.73 seconds. |
| `python -m pytest -q -m "not cpu_backend and not real_data_smoke"` before labeling the synthetic fine-tuning cases | **Passed**. 179 passed, three skipped, and 12 deselected. The selector still included the synthetic fine-tuning cases. One Windows test cleanup warning exposed an open SQLite handle. |
| `python -m pytest -q -m "not cpu_backend and not real_data_smoke"` after labeling fine-tuning and closing the SQLite handle | **Passed**. 179 passed, three skipped, and 15 deselected in 84.70 seconds with no cleanup warnings. |
| `python -m pytest -q -rs tests/test_artifacts.py tests/test_training_storage.py tests/test_integrity.py tests/test_runtime.py tests/test_pretrained.py -m "not cpu_backend and not real_data_smoke"` | **Passed**. 37 passed, three skipped, and three deselected. Windows symlink creation lacked permission. The Linux detached-worker test and opt-in dataset regression also skipped. |
| `python -m pytest -q -rs tests/test_artifacts.py tests/test_training_storage.py` and `ict clean --dry-run --older-than-hours 0` on D: | **Passed**. Eleven passed and one Windows symlink case skipped. The preview listed the interrupted session and performed no deletion. |
| Real SMT training, GPU training, and native Linux, WSL and macOS runs | **Not run**. The requested run used synthetic fixtures on Windows CPU. |

## V2 visual inspection artifacts

The visual `ict inspect` mode prints one structured JSON result. With `--visual-output outputs/<inspection-root>`, it publishes a fresh UUID directory atomically. The directory contains `inspection.json` with model, checkpoint, composition, fit populations, decisions and failure codes. Results contain the source image SHA-256 and dimensions. Original image bytes and crops are read-only.

`--visualize` also publishes `boxes.png`, raw and aligned ROI maps in per-ROI NPZ files, and `image-heatmap.npz` with a raw original-coordinate response and a Boolean valid mask. Projection removes recorded input padding before resizing into the actual crop bounds. Overlaps use pixelwise max for the selected anomaly model. `image-heatmap.png` normalizes display values over covered pixels and uses transparency for uncovered pixels. Both representations show model response. Pixel-level segmentation accuracy is unverified. The profile can bound total retained ROI map pixels with `max_heatmap_pixels`. [V2 integrated visual inspection](models.md#v2-integrated-visual-inspection)
