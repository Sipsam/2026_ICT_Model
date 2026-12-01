# Inspection REST API

## V2 visual inspection API

The V2 image-only service runs the same detector ? ROI ? classifier and anomaly ? fusion engine as
`ict inspect --visual-config` with one detector, one ROI classifier, and one
ROI anomaly detector. The application backend can supply source IDs. Proposed application responsibilities
include product and process metadata, authentication, result history, manual review
and correction, audit trails, reporting/export, dashboards and business acceptance
policy. Confirm these responsibilities with the backend team. The V2 service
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
