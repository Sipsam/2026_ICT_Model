# Inspection REST API

## V2 visual inspection API

The V2 image-only service runs the same Architecture D engine as
`ict inspect --visual-config` with one detector, one ROI classifier, and one
ROI anomaly detector. The application backend supplies source IDs and owns
products, accounts, inspection history, and human review. The V2 service
returns evidence and verdicts synchronously and handles uploads in memory.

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

Schema 1 supports Workspace references. The export contains only the manifest.
Moving the complete Workspace preserves relative references if the engine and
backends remain compatible. Self-contained portable export is unavailable.
The manifest records research eligibility and backend and initialization licenses.
Deployment and redistribution eligibility require separate evidence.
See [license details](licenses.md).

### HTTP contract

| Method and path | Behavior |
| --- | --- |
| GET /health | Returns 200 when the HTTP application is running. |
| GET /ready | Returns 200 with the active bundle ID after verification and initialization. Returns 503 if the bundle is unavailable. |
| GET /v1/models | Returns the active bundle and model IDs, scales, detection task, class order, fingerprints, evidence status, and eligibility. |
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
order, and anomaly scores use the model's native scale. `normal_quantile`
is a rank against the calibration normal population. Inapplicable scores
are `null`. Supplied-ground-truth ROI diagnostics use the
`supplied_roi_diagnostic` status and stay outside integrated fusion signals.
An object can flag `unknown_anomaly` without attributing a known defect type.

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

## Legacy inspection API

The optional FastAPI server runs the same `InspectionService` as `ict inspect`. It returns version 1 inspection results with the same canonical class IDs, original-image pixel boxes, thresholds, and provenance. See the [shared inspection contracts](inspection-interface.md).

## Local startup

```text
python -m pip install -e ".[api]"
python -m ict_pipeline.api
```

The launcher binds to `127.0.0.1:8000` and starts one worker. It serves the interactive OpenAPI UI at `http://127.0.0.1:8000/docs` and the JSON specification at `/openapi.json`. The specification includes multipart request examples and structured errors. The default model IDs are `mock-empty` and `mock-defect`. Mock mode runs on CPU with Pillow and needs no model weights or dataset.

The [inspection dashboard](inspection-dashboard.md) is available at `http://127.0.0.1:8000/dashboard` on a loopback bind. It reads the same history and statistics API as other clients.

## Registering a finalized Faster R-CNN

The API also accepts a detector produced by `ict integrity finalize-detector`.
Use a relative path below `model_root`; never send a local checkpoint path in an
HTTP request. The finalized directory must contain `best.pt` and
`finalization.json`.

```json
{
  "host": "127.0.0.1",
  "port": 8000,
  "model_root": "D:/artifacts/ict-results",
  "models": {
    "faster-rcnn-final": {
      "mode": "finalized",
      "model": "faster_rcnn",
      "run": "group-retraining/2553967b4400a43f9f60653c9550f86c48cdb1d983c50c8c506ce48be4f24b55/finalized-detector/1b1792bf7b1445ff88b8272b2bfa743e",
      "checkpoint": "best",
      "device": "cpu",
      "trust_finalization": true
    }
  }
}
```

Set `ICT_API_CONFIG` to this JSON file before startup. The server verifies the
receipt fingerprint, canonical finalization status, Faster R-CNN architecture,
layout, image size, recorded best epoch and losses, and the raw `best.pt`
SHA-256 before loading. An invalid or changed checkpoint keeps the public model
ID unavailable. This mode does not create or modify `run.json`.

PowerShell:

```powershell
$env:ICT_API_CONFIG = 'C:\approved\ict-api-models.json'
python -m ict_pipeline.api
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/models'
```

## Routes

| Method and path | Successful response |
| --- | --- |
| `GET /health` | `200` with `status: ok` when all configured models loaded, or `status: degraded` when some loaded. If none loaded, the API returns `503 model_unavailable`. |
| `GET /v1/models` | `200` with model IDs, mode, availability, and the input kind for product models. |
| `GET /v1/sources/status` | `200` with the process-local input stream status, source health, and bounded queue metrics. The state is `disabled` when no stream is configured. |
| `POST /v1/inspections` | `201` with a stored result and a relative `Location` header. |
| `POST /v1/inspections/multimodal` | `201` with a stored product result and a relative `Location` header. |
| `POST /v1/inspections/batch` | `200` with one item per upload, in upload order, including per-item status and a stored inspection or error. |
| `GET /v1/inspections/{inspection_id}` | `200` with the stored result for a server-issued UUID. |
| `GET /v1/inspections/{inspection_id}/image` | `200` with the original JPEG or PNG bytes when a matching original is staged under the configured `image_root`. |
| `GET /v1/inspections` | `200` with a page of stored inspections and the total matching count. |
| `GET /v1/inspections/export` | `200` with a downloadable JSON or CSV page. |
| `GET /v1/statistics/summary` | `200` with inspection and detection totals and inspection counts by status and model ID. |
| `GET /v1/statistics/defects` | `200` with inspection and detection counts grouped by defect class. |
| `GET /v1/statistics/trends` | `200` with inspection counts grouped by UTC day. |

Send a `multipart/form-data` body with a text field named `details` containing JSON. Send one `image` file field for an image inspection or repeat `images` in upload order for a batch. Product requests use the same image part when an image is available. Set each file part's MIME type to `image/jpeg` or `image/png`. The server verifies the declared MIME against the decoded format and accepts only single-frame images. The filename is ignored, and coordinates refer to the encoded image grid.

A single request uses this `details` object.

```json
{
  "schema_version": 1,
  "model_id": "mock-defect",
  "request_id": "request-1",
  "source_id": "camera-3",
  "expected_size": {"width": 1280, "height": 720},
  "sensor": {"source_id": "session-19", "values": {"temperature": 23.4, "vibration": 0.03}}
}
```

`model_id`, `request_id`, and `source_id` are required. Version defaults to 1. `expected_size` and `sensor` are optional. Sensor values accept the five finite SMT measurement channels `temperature`, `humidity`, `vibration`, `acceleration`, and `noise`. Inference uses pixels only. The store retains the sanitized sensor source ID for correlation. Use non-sensitive identifiers. Arbitrary metadata and paths are rejected.

A batch selects one model for all images. Each item supplies the same image metadata as a single request, with the model selected at the batch level.

```json
{
  "schema_version": 1,
  "model_id": "mock-empty",
  "items": [
    {"request_id": "request-1", "source_id": "camera-3"},
    {"request_id": "request-2", "source_id": "camera-3"}
  ]
}
```

The batch validates the whole metadata object and requires one metadata item per file. The response has `schema_version: 1` and `items`. Each item has a zero-based `index`, an HTTP-style `status`, and either `inspection` or `error`, with the other field set to null. Per-item failures allow other items to finish and be stored. A request-level rejection or processing timeout produces a top-level HTTP error. A timed-out batch publishes no inspection records.

## Results and errors

Product requests use `POST /v1/inspections/multimodal` with a configured product
`model_id` and multipart `details`. The `image` part is optional for
sensor-only requests. The version 1 stored inspection includes
`result.multimodal` when product evidence is present. Existing image requests and
responses keep their original shape.
[Product REST configuration and request examples](multimodal-inference.md#serve-product-inspections)

A stored inspection includes `schema_version`, `inspection_id`, UTC `created_at`, `model_id`, and the shared versioned `result`. `result.detections` carries canonical class IDs and names, original AI Hub category IDs, confidence, and `bbox_xyxy` in absolute pixels. Mock results always carry `provenance.mode: "mock"` and a scenario, with `outcome: "review_required"` and `reason: "simulated_prediction"`. A real prediction with retained detections returns `defect_detected`. An empty real prediction requires review. The HTTP service never issues a `pass` decision.

Top-level errors have the following structure. The server-generated ID also appears in the `X-Request-ID` response header and structured access log. It is separate from the caller's `request_id` in inspection metadata.

```json
{
  "request_id": "679de798cf784be6b55acd91d5ec1602",
  "error": {
    "code": "dimension_mismatch",
    "message": "Image dimensions differ from expected_size."
  }
}
```

| HTTP status | Typical causes |
| --- | --- |
| `400` | Malformed multipart data, missing parts, or too many parts. |
| `401`, `403` | Missing or invalid bearer token, or a request blocked by local access rules. |
| `404` | Unknown model or missing or expired inspection. |
| `405` | Unsupported HTTP method. |
| `408` | Upload deadline elapsed. |
| `413` | Request body or image exceeds the configured byte limit. |
| `415` | Unsupported request or file MIME type. |
| `422` | Invalid query parameters or metadata, image corruption, MIME/format mismatch, dimension limit, or mismatch with `expected_size`. |
| `429` | Request capacity or inference worker occupied. The response carries `Retry-After: 1`. |
| `500` | Prediction or other internal failure. |
| `503` | The selected model or inspection store is unavailable, or the injected repository lacks history support. |
| `504` | The inference deadline elapsed. |

## curl examples

These commands use shell single quotes for JSON. In Windows PowerShell, call `curl.exe` and use a curl form text file such as `details=<details.json` if PowerShell alters the quotes.

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models

curl -i http://127.0.0.1:8000/v1/inspections \
  -F 'image=@part.png;type=image/png' \
  -F 'details={"model_id":"mock-defect","request_id":"request-1","source_id":"camera-3"}'

curl http://127.0.0.1:8000/v1/inspections/batch \
  -F 'images=@part.png;type=image/png' \
  -F 'images=@other.jpg;type=image/jpeg' \
  -F 'details={"model_id":"mock-empty","items":[{"request_id":"1","source_id":"camera-3"},{"request_id":"2","source_id":"camera-3"}]}'

# Replace INSPECTION_ID with the UUID returned by a successful request.
curl http://127.0.0.1:8000/v1/inspections/INSPECTION_ID

curl 'http://127.0.0.1:8000/v1/inspections?mode=mock&defect_class=cold_solder&limit=25'
curl 'http://127.0.0.1:8000/v1/statistics/defects?mode=mock'
curl -o history.csv 'http://127.0.0.1:8000/v1/inspections/export?mode=mock&format=csv&limit=100'
```

## History filters and statistics

History, exports, and statistics also accept `modality=image|sensor|paired`.
This filters submitted evidence, including verified pairs scored via the image
fallback. Legacy records with an image descriptor match `image`. Production
statistics exclude simulated, untrained, and unavailable product predictions.

All history and statistics routes accept these filters. Combine them to narrow the set of inspections.

| Query parameter | Value |
| --- | --- |
| `created_from` | Inclusive ISO 8601 timestamp with an offset, such as `2026-01-01T00:00:00Z`. |
| `created_before` | Exclusive ISO 8601 timestamp with an offset. It must be after `created_from` when both are supplied. |
| `status` | `defect_detected`, `review_required`, `inference_failed`, or `pass` as defined by the shared inspection contract. |
| `defect_class` | `cold_solder`, `misalignment`, `short`, `missing_component`, or `tombstone`. Matches an inspection containing at least one such detection. |
| `model_id` | Public model ID used for the inspection. It can be an ID from a previous configuration. |
| `model` | Detector family, one of `yolo`, `faster_rcnn`, or `rt_detr`. Mock records have no detector family. |
| `mode` | `real`, `mock`, or `all`. Statistics default to `real`. History and export default to `all`. |
| `inspection_id` | Exact version 4 inspection UUID. Combines with the other filters. |

List and export accept `order=newest|oldest` (default `newest`), `limit` (1–500, default 100), and zero-based `offset` (default 0). Rows are ordered by UTC creation time and then inspection ID in the same direction. The JSON page has `schema_version: 1`, `total`, `limit`, `offset`, and `items` containing ordinary stored inspections. `total` counts matching inspections before pagination. Offset pages may shift between requests as new records arrive or old ones expire. Set a fixed upper time bound when paging through live history.

Export accepts `format=json|csv` (default `json`) and applies the same pagination. It returns `Content-Disposition` and the `X-Total-Count`, `X-Limit`, and `X-Offset` headers. CSV has one row per inspection, with `detections_json` and `record_json` columns for nested data. Identifier cells in CSV are escaped for spreadsheet formulas. Use `ict history export` for a full filtered export in one operation.

Summary returns `schema_version: 1`, the selected `mode`, `total_inspections`, `total_detections`, `by_status`, and `by_model`. The last two fields map outcome or public model ID to inspection count. Defects and trends return `schema_version: 1`, `mode`, and `items`. Defect rows contain `class_name`, `inspection_count`, and `detection_count`. An inspection with three `cold_solder` boxes contributes one inspection and three detections to that class. The class filter selects whole inspections, and aggregates count all detections on those inspections. Trend rows contain UTC `date` and `inspection_count`, ordered by date. Absent groups and days are omitted. An empty match produces zero totals, empty maps, and empty item arrays.

## Python example

This example uses HTTPX, available through the `test-api` extra.

```python
import json
import os
from pathlib import Path

import httpx

token = os.environ.get("ICT_API_TOKEN")
headers = {"Authorization": f"Bearer {token}"} if token else {}
details = {"model_id": "mock-defect", "request_id": "request-1", "source_id": "camera-3"}
with httpx.Client(base_url="http://127.0.0.1:8000", headers=headers, timeout=60.0) as client:
    with Path("part.png").open("rb") as image:
        submission = client.post(
            "/v1/inspections",
            data={"details": json.dumps(details)},
            files={"image": ("part.png", image, "image/png")},
        )
        submission.raise_for_status()

    stored = client.get(submission.headers["Location"])
    stored.raise_for_status()
    result = stored.json()["result"]
    print(result["provenance"]["mode"], result["outcome"], result["detections"])
```

## Server settings and trusted checkpoints

Set `ICT_API_CONFIG` to a local JSON configuration file. Paths are relative to the server's working directory unless absolute. Model `run` paths are relative to `model_root`. A supplied `models` object replaces the default catalog. Restart the server to load a changed configuration or replace a checkpoint.

```json
{
  "host": "127.0.0.1",
  "port": 8010,
  "storage_root": "outputs/inspection-api",
  "storage_backend": "sqlite",
  "database_name": "inspections.sqlite3",
  "model_root": "runs/training",
  "retention_seconds": 604800,
  "models": {
    "simulated": {"mode": "mock", "scenario": "defect"},
    "line-3": {
      "mode": "real",
      "model": "faster_rcnn",
      "run": "completed-run/faster_rcnn",
      "trust_run": true,
      "checkpoint": "best",
      "device": "cpu"
    }
  }
}
```

Real mode supports `yolo`, `faster_rcnn`, and `rt_detr` with the matching detector extra already installed. Give each model a distinct public ID. Real models require an explicitly trusted completed ICT run and canonical label policy. Native YOLO deserialization can execute code, so restrict the model root to administrator-controlled files and trust the entire run. An optional `expected_fingerprint` pins the ICT checkpoint fingerprint from a trusted channel. The server also accepts `checkpoint: "last"`, a supported `device`, an `image_size` override, and `thresholds` with `confidence` and `nms_iou`. An incompatible run is listed as unavailable. Requests for its ID fail with `503`. Each model loads once at startup and the server keeps up to `max_loaded_models` real models resident (default 3). Select this limit according to available host or accelerator memory.

| Limit | Default |
| --- | --- |
| `max_request_bytes` | 24 MiB including the multipart fields and framing |
| `max_image_bytes` | 8 MiB per encoded file |
| `max_width`, `max_height`, `max_pixels` | 6000 × 6000 bounds with a 16 million pixel cap |
| `max_batch_items` | 8 images |
| `max_concurrent_requests` | 4 admitted HTTP requests |
| `upload_timeout_seconds` | 15 seconds to read the request |
| `inference_timeout_seconds` | 30 seconds for image decode and inference for the entire request or batch |
| `retention_seconds` | null, so stored records remain available indefinitely |

The API has one inference worker per process and rejects work when that worker is occupied. The deadline stops waiting for the result. Native inference already in progress can continue, and the worker remains occupied until it returns. Pending batch items are skipped after cancellation. Orderly shutdown waits for the worker. Request bodies are bounded and parsed in memory, so size and concurrency limits also determine upload memory usage.

## Opt-in input stream

Set the server-owned `input_stream` object to start one camera and optional sensor source pair during application startup. The status route is read-only, uses the same access controls as history, and returns a version 1 snapshot even if the stream reports a failure. Status excludes local paths, camera URLs, identifiers for individual samples, and sensor measurements. Existing upload endpoints and `/health` retain their contracts. Stream results use the existing inspection record format and carry source and alignment evidence under `result.metadata.streaming`. [Input configuration and status fields](input-streaming.md)

## Storage and access controls

The default file repository publishes one versioned JSON record per successful inspection under `storage_root`. It uses a same-directory atomic, insert-only write on a filesystem that supports hard links, such as NTFS. Each batch item is committed independently. Uploaded bytes may be copied to a private temporary working directory for the detector and are cleaned up after the operation. The service does not retain sensor readings, upload filenames, or raw request bodies as records. Keep the output and model roots private and separate from source data.

Select `storage_backend: "sqlite"` for indexed history and aggregate queries. The SQLite file lives under `storage_root` and uses `database_name`, which defaults to `inspections.sqlite3`. Existing JSON files can be imported explicitly. With a configured retention period, expired records return `404` and are omitted from history, statistics, and exports. For backup, restoration, migration, and opt-in batch removal of expired SQLite rows, see the [inspection database guide](inspection-database.md).

Without a token the server requires a loopback peer, loopback Host header, and same-origin browser requests. Set a strong `ICT_API_TOKEN` in the process environment to require bearer auth on the API, including stored results, images, exports, and OpenAPI. The dashboard shell and its fixed static assets require a loopback bind, peer, and Host, with the same Origin check as the local API. In token mode the shell opens locally and the browser sends the supplied token on each API call. The launcher requires a token for non-loopback binds. For token-protected OpenAPI, fetch `/openapi.json` with an authenticated client. Keep the server off public networks unless it sits behind TLS, authenticated access controls, and rate limits. The built-in bearer token grants access to the entire model catalog and result store. For shared deployment, use an authenticated gateway with appropriate per-user authorization, disable raw access logs, and keep direct access to the application private.

Original-byte retention and retrieval are opt-in through the server-owned
`image_root` setting. When enabled, a successful uploaded JPEG or PNG is staged
before the SQLite or file record is published. The SHA-256, format, and
dimensions are checked. Files are named only from the lowercase image SHA-256,
never from a caller filename or path. Temporary writes are fsync'd and published
atomically; duplicates are accepted only after exact verification, and conflicts
prevent record persistence rather than creating partial state. If omitted,
history still works without image retrieval.

The route looks up a visible inspection by UUID and verifies staged bytes,
format, dimensions, and hash. Use a private, administrator-controlled directory
and monitor private storage capacity. The route accepts no filesystem location
from the client and returns `404 inspection_image_unavailable` for unstaged or
mismatched images. Unknown or expired inspections return
`404 inspection_not_found`. See [staging original images](inspection-dashboard.md#original-images).

## Python integration and tests

Use `ict_pipeline.api.app.create_app(APISettings(...))` with ASGI lifespan enabled. The factory accepts an `InspectionRepository` and a predictor factory for integration and test use. The file and SQLite stores implement `add(record)`, `get(inspection_id)`, and the optional `InspectionHistory` protocol. An injected repository with only `add` and `get` remains supported and returns `503 history_unavailable` on the new history and statistics routes. Existing CLI callers can keep using `ict inspect` or `InspectionService.inspect` with local paths.

```text
python -m pip install -e ".[api,test,test-api]"
python -m pytest -m "not cpu_backend and not real_data_smoke"
```

API tests generate small images and checkpoint fixtures and replace detector inference with deterministic predictors. Model execution, calibration, and deployment performance require separate validation with trusted checkpoints.
