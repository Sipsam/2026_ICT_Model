"""Versioned, stateless HTTP interface for a verified visual inspection bundle."""

import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from ..config.settings import ResourceSettings
from ..inspection.bundle_selection import load_selected_bundle as load_bundle
from ..inspection.contracts import Contract, Identifier, ImageSource, SchemaVersion, VisualError
from ..inspection.visual_config import SHA256
from ..workspace import Workspace, new_run_id
from .admission import InferenceAdmission
from .errors import APIError
from .schemas import ErrorInfo, ErrorResponse
from .settings import SAFE_METHODS, ReverseProxySettings, is_loopback
from .uploads import read_form

if TYPE_CHECKING:
    from ..app.settings import AppSettings

logger = logging.getLogger("uvicorn.error.ict_visual")
Decision = Literal["normal", "defective", "review_required", "inference_failed"]


class VisualUploadSettings(Contract):
    max_request_bytes: int = Field(default=32 * 1024**2, ge=1024, le=128 * 1024**2)
    max_batch_size: int = Field(default=8, ge=1, le=32)
    max_dimension: int = Field(default=8192, ge=1, le=25_000_000)
    upload_timeout_seconds: float = Field(default=15.0, gt=0, le=120)


class ImageDetails(Contract):
    request_id: Identifier | None = None
    source_id: Identifier | None = None
    domain: Identifier | None = None

    @field_validator("request_id")
    @classmethod
    def ascii_request_id(cls, value: str | None) -> str | None:
        if value is not None and not value.isascii():
            raise ValueError("Use an ASCII request ID.")
        return value


class BatchDetails(Contract):
    items: list[ImageDetails] = Field(min_length=1, max_length=32)


class VisualObject(Contract):
    roi: dict[str, JsonValue]
    detector: dict[str, JsonValue]
    classification: dict[str, JsonValue] | None
    anomaly: dict[str, JsonValue] | None
    decision: dict[str, JsonValue]
    failures: list[dict[str, JsonValue]]
    overlapping_rois: list[str]
    research_normal_candidate: bool


class InspectionResponse(Contract):
    schema_version: SchemaVersion
    request_id: Identifier
    bundle_id: SHA256
    source_id: Identifier | None
    source: ImageSource
    state: Decision
    execution: Literal["complete", "incomplete", "failed"]
    quality: str
    domain: str
    domain_evidence: str | None = None
    coverage: dict[str, JsonValue]
    reasons: list[str]
    failures: list[dict[str, JsonValue]]
    objects: list[VisualObject]
    rejected_candidates: list[dict[str, JsonValue]]
    detector: dict[str, JsonValue] | None = None
    provenance: dict[str, JsonValue]
    research_only: Literal[True]
    deployment_eligible: Literal[False]
    research_normal_candidate: bool
    elapsed_ms: float = Field(ge=0)


class BatchItem(Contract):
    index: int
    request_id: Identifier
    source_id: Identifier | None
    status: int
    inspection: InspectionResponse | None
    error: ErrorInfo | None


class BatchResponse(Contract):
    schema_version: SchemaVersion = 1
    request_id: Identifier
    bundle_id: SHA256
    items: list[BatchItem]


class ModelInfo(Contract):
    schema_version: SchemaVersion
    bundle_id: SHA256
    engine: str
    profile_identity: SHA256
    models: dict[str, dict[str, JsonValue]]
    shared_protocol_verified: bool
    independent_system_evaluation: Literal[False] = False
    research_only: Literal[True]
    deployment_eligible: Literal[False]
    source_research_bundle_id: SHA256 | None = None
    redistribution_verified: Literal[False] | None = None


class Readiness(Contract):
    status: Literal["ready", "not_ready"]
    bundle_id: SHA256 | None
    error: str | None


def _json_record(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_record(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_record(item) for item in value]
    if type(value).__module__.startswith("numpy"):
        from numpy import generic

        if isinstance(value, generic):
            scalar = value.item()
            if isinstance(scalar, (bool, Integral, Real)):
                return _json_record(scalar)
    raise TypeError("Unsupported inspection response value.")


def _models(manifest) -> ModelInfo:
    public_fields = (
        "id", "task", "class_order", "scale", "encoder", "run_id", "run_json_sha256", "sha256",
        "calibration_status", "calibration_fingerprint", "method", "policy_status", "policy_fingerprint",
    )
    return ModelInfo(
        schema_version=manifest.schema_version, bundle_id=manifest.bundle_id, engine=manifest.engine,
        profile_identity=manifest.profile_identity,
        models={family: {
            **{key: component[key] for key in public_fields},
            "score_semantics": component["score_contract"]["score"],
            "backend_license": component["license"]["backend"],
        } for family, component in manifest.components.items()},
        shared_protocol_verified=manifest.exposure["shared_protocol_verified"],
        independent_system_evaluation=False,
        research_only=manifest.research_only, deployment_eligible=manifest.deployment_eligible,
        **({"source_research_bundle_id": manifest.source.bundle_id,
            "redistribution_verified": manifest.redistribution_verified} if hasattr(manifest, "portable_id") else {}),
    )


@dataclass(frozen=True)
class ImageUpload:
    details: ImageDetails
    request_id: str
    data: bytes | APIError


@dataclass(frozen=True)
class InferenceOutcome:
    item: BatchItem
    source: ImageSource | None
    elapsed_ms: float
    failure_codes: tuple[str, ...]


def inspect_upload(inspector, public: ModelInfo, upload: ImageUpload, max_dimension: int, index: int) -> InferenceOutcome:
    source = None
    started = perf_counter()
    inspection, error, failure_codes = None, None, ()
    try:
        if isinstance(upload.data, APIError):
            raise upload.data
        record = inspector.inspect(upload.data, upload.request_id, domain=upload.details.domain,
                                   max_dimension=max_dimension, detailed_input_errors=True).record
        if record["source"] is None:
            code = record["failures"][0]["code"]
            raise APIError(code if code in ("unsupported_image_format", "image_dimensions_exceeded",
                                           "resource_exhaustion") else "invalid_image")
        source = ImageSource.model_validate(record["source"])
        if record["execution"] == "failed" and "detector" not in record:
            failure_codes = tuple(failure["code"] for failure in record["failures"])
            code = failure_codes[0]
            raise APIError("resource_exhaustion" if code == "resource_exhaustion" else "prediction_failed")
        coverage = record["coverage"]
        if coverage.get("reference") is not None:
            coverage = {**coverage, "reference": public.profile_identity}
        # Use the public bundle projection and explicit runtime fields. Keep
        # Workspace and training paths in the local manifest.
        inspection = InspectionResponse.model_validate(_json_record({
            **record, "bundle_id": public.bundle_id, "source_id": upload.details.source_id,
            "coverage": coverage,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "provenance": {
                "models": public.models, "dataset_identity": inspector.config.dataset_identity,
                "development_protocol_identity": inspector.config.development_protocol_identity,
                "shared_protocol_verified": public.shared_protocol_verified,
                "independent_system_evaluation": public.independent_system_evaluation,
                "profile_identity": public.profile_identity,
                **({"source_research_bundle_id": public.source_research_bundle_id,
                    "redistribution_verified": public.redistribution_verified}
                   if public.source_research_bundle_id else {}),
            },
        }))
    except APIError as exc:
        error = exc
    except MemoryError:
        error = APIError("resource_exhaustion")
    except Exception as exc:
        logger.error("Visual inspection failed (%s)", type(exc).__name__)
        error = APIError("internal_error")
    item = BatchItem(
        index=index, request_id=upload.request_id, source_id=upload.details.source_id,
        status=error.status if error else 200, inspection=inspection, error=error.info if error else None,
    )
    return InferenceOutcome(item, source, (perf_counter() - started) * 1000, failure_codes)


def _inspect(inspector, public: ModelInfo, uploads: list[ImageUpload], max_dimension: int) -> list[BatchItem]:
    return [inspect_upload(inspector, public, upload, max_dimension, index).item
            for index, upload in enumerate(uploads)]


async def _uploads(request: Request, limits: VisualUploadSettings, max_bytes: int, *, batch: bool):
    field = "images" if batch else "image"
    form = await read_form(request, limits, limits.max_batch_size if batch else 1)
    try:
        files = form.getlist(field)
        details = form.getlist("details")
        if (set(form) - {field, "details"} or not files or any(not isinstance(file, UploadFile) for file in files)
                or len(details) > 1 or (details and not isinstance(details[0], str))):
            raise APIError("malformed_request")
        try:
            if not details:
                metadata = [ImageDetails() for _ in files]
            elif batch:
                metadata = BatchDetails.model_validate_json(details[0]).items
            else:
                metadata = [ImageDetails.model_validate_json(details[0])]
        except ValidationError:
            raise APIError("invalid_request") from None
        if len(metadata) != len(files):
            raise APIError("invalid_request")
        ids = [item.request_id or (new_run_id() if batch else request.state.request_id) for item in metadata]
        if len(set(ids)) != len(ids):
            raise APIError("invalid_request")
        uploads = []
        for file, item, request_id in zip(files, metadata, ids, strict=True):
            uploads.append(ImageUpload(item, request_id, await read_image_upload(file, max_bytes)))
        return uploads
    finally:
        await form.close()


async def read_image_upload(file: UploadFile, max_bytes: int) -> bytes | APIError:
    if file.size is not None and file.size > max_bytes:
        return APIError("image_too_large")
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        return APIError("image_too_large")
    if not data:
        return APIError("invalid_image")
    return data


def _multipart(*, batch: bool, max_batch_size: int = 1) -> dict:
    binary = {"type": "string", "format": "binary"}
    field = "images" if batch else "image"
    details = ImageDetails.model_json_schema()
    if batch:
        details = {"type": "object", "required": ["items"], "additionalProperties": False, "properties": {
            "items": {"type": "array", "items": details, "minItems": 1, "maxItems": max_batch_size},
        }}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": [field], "properties": {
            field: {"type": "array", "items": binary, "minItems": 1, "maxItems": max_batch_size} if batch else binary,
            "details": {"type": "string", "description": "Optional JSON-encoded request metadata.",
                        "contentMediaType": "application/json", "contentSchema": details},
        },
    }}}}}


def _load_configured_bundle(workspace, reference, resources, expected_id):
    if reference is None:
        from ..inspection.distribution import resolve_default

        reference, expected_id = resolve_default(workspace)
    return load_bundle(workspace, reference, resources, expected_id)


def create_visual_app(
    workspace: Workspace, reference: str | None, resources: ResourceSettings, *,
    expected_id: str | None = None, limits: VisualUploadSettings = VisualUploadSettings(), loopback_only: bool = False,
    app_settings: "AppSettings | None" = None, frontend_dist: Path | None = None,
    reverse_proxy: ReverseProxySettings | None = None,
) -> FastAPI:
    if frontend_dist is not None and app_settings is None:
        raise ValueError("Frontend serving requires an application root.")
    if reverse_proxy is not None and (not loopback_only or app_settings is None):
        raise ValueError("Reverse proxy mode requires a loopback bind and an application root.")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        admission = InferenceAdmission()
        app.state.admission = admission
        app.state.executor = admission.executor
        started = perf_counter()
        async with AsyncExitStack() as stack:
            if app_settings is not None:
                from ..app.lifecycle import application_lifespan

                try:
                    await stack.enter_async_context(application_lifespan(app, app_settings, workspace))
                except Exception as exc:
                    from ..app.db_error import display_error

                    await admission.close()
                    app.state.admission = None
                    app.state.executor = None
                    raise RuntimeError(display_error(exc)) from None
            stack.push_async_callback(admission.close)
            try:
                manifest, inspector = await asyncio.get_running_loop().run_in_executor(
                    admission.executor, _load_configured_bundle, workspace, reference, resources, expected_id,
                )
                app.state.active = (_models(manifest), inspector)
                app.state.startup_error = None
                del inspector
                logger.info("Visual bundle ready in %.2f seconds", perf_counter() - started)
            except VisualError as exc:
                if exc.code in ("bundle_missing", "portable_file_missing", "default_bundle_missing"):
                    app.state.startup_error = "bundle_not_ready"
                elif exc.code == "resource_exhaustion":
                    app.state.startup_error = exc.code
                elif exc.stage in ("bundle", "artifact_verification", "portable_bundle"):
                    app.state.startup_error = "incompatible_bundle"
                else:
                    app.state.startup_error = "model_initialization_failed"
                logger.error("Visual bundle startup failed (%s) after %.2f seconds", exc.code, perf_counter() - started)
            except Exception as exc:
                app.state.startup_error = "model_initialization_failed"
                logger.error("Visual bundle startup failed (%s) after %.2f seconds",
                             type(exc).__name__, perf_counter() - started)
            try:
                yield
            finally:
                app.state.admission = None
                app.state.executor = None
                app.state.active = None
                app.state.startup_error = "bundle_not_ready"

    authorize = None
    if app_settings is not None:
        from ..app.access import authorize

    app = FastAPI(title="ICT Visual Inspection", version="1.0.0", lifespan=lifespan,
                  docs_url=None if reverse_proxy else "/docs", redoc_url=None if reverse_proxy else "/redoc",
                  openapi_url=None if reverse_proxy else "/openapi.json", redirect_slashes=app_settings is None)
    app.state.active = None
    app.state.admission = None
    app.state.executor = None
    app.state.startup_error = "bundle_not_ready"
    identifier = TypeAdapter(Identifier)

    @app.middleware("http")
    async def identify(request: Request, call_next):
        request.state.request_id = new_run_id()
        try:
            if reverse_proxy is not None:
                if not reverse_proxy.allows(request):
                    raise APIError("proxy_access_required")
            elif loopback_only or app_settings is not None:
                host = request.headers.get("host")
                origins = request.headers.getlist("origin")
                local_origin = [f"{request.scope['scheme']}://{host}"]
                path = request.scope["path"]
                app_mutation = (app_settings is not None and request.method not in SAFE_METHODS
                                and path.startswith(("/api/", "/v1/")))
                try:
                    local_host = bool(host and is_loopback(request.url.hostname or ""))
                except (UnicodeError, ValueError):
                    local_host = False
                if (not local_host or request.client is None or not is_loopback(request.client.host)
                        or ((origins or app_mutation) and origins != local_origin)):
                    raise APIError("local_access_required")
            requested = request.headers.getlist("x-request-id")
            if requested:
                if len(requested) != 1 or not requested[0].isascii():
                    raise APIError("invalid_request")
                request.state.request_id = identifier.validate_python(requested[0])
            if authorize is not None:
                await run_in_threadpool(authorize, request, secure=reverse_proxy is not None)
            response = await call_next(request)
        except APIError as exc:
            response = exc.response(request.state.request_id)
        except ValidationError:
            response = APIError("invalid_request").response(request.state.request_id)
        except Exception as exc:
            logger.error("Visual HTTP request failed (%s)", type(exc).__name__)
            response = APIError("internal_error").response(request.state.request_id)
        response.headers["X-Request-ID"] = request.state.request_id
        if app_settings is not None:
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
        cache = getattr(request.state, "frontend_cache_control", "no-store")
        response.headers["Cache-Control"] = cache if response.status_code in (200, 206, 304) else "no-store"
        return response

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        return exc.response(request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return APIError("method_not_allowed" if exc.status_code == 405 else "not_found").response(
            request.state.request_id, headers=exc.headers,
        )

    @app.get("/health")
    async def health() -> dict[str, Literal["ok"]]:
        return {"status": "ok"}

    @app.get("/ready", response_model=Readiness, responses={503: {"model": Readiness}})
    async def ready(request: Request):
        active = app.state.active
        principal = getattr(request.state, "principal", None)
        details = app_settings is None or (principal is not None and not principal.account["password_reset_required"])
        state = Readiness(status="ready" if active else "not_ready",
                          bundle_id=active[0].bundle_id if active and details else None,
                          error=app.state.startup_error if details else None)
        return JSONResponse(state.model_dump(mode="json"), status_code=200 if active else 503)

    @app.get("/v1/models", responses={503: {"model": ErrorResponse}}, response_model_exclude_unset=True)
    async def models() -> ModelInfo:
        if app.state.active is None:
            raise APIError(app.state.startup_error)
        return app.state.active[0]

    async def predict(request: Request, *, batch: bool):
        active = app.state.active
        if active is None:
            raise APIError(app.state.startup_error)
        admission = app.state.admission
        with admission.reserve():
            public, inspector = active
            uploads = await _uploads(request, limits, inspector.config.profile.max_bytes, batch=batch)
            if not batch:
                request.state.request_id = uploads[0].request_id
            future = admission.start(_inspect, inspector, public, uploads, limits.max_dimension)
            return public, await asyncio.shield(future)

    errors = {code: {"model": ErrorResponse} for code in (400, 403, 408, 413, 415, 422, 429, 500, 503)}

    @app.post("/v1/predictions", openapi_extra=_multipart(batch=False), responses=errors)
    async def single(request: Request) -> InspectionResponse:
        _, (item,) = await predict(request, batch=False)
        if item.error:
            raise APIError(item.error.code)
        return item.inspection

    @app.post("/v1/predictions/batch", openapi_extra=_multipart(batch=True, max_batch_size=limits.max_batch_size),
              responses=errors)
    async def batch(request: Request) -> BatchResponse:
        public, items = await predict(request, batch=True)
        return BatchResponse(request_id=request.state.request_id, bundle_id=public.bundle_id, items=items)

    if app_settings is not None:
        from ..app.routes import install_routes

        from ..app.auth_routes import install_auth_routes

        install_routes(app, app_settings, limits)
        install_auth_routes(app)
        if frontend_dist is not None:
            from ..app.frontend import install_frontend

            install_frontend(app, frontend_dist, app_root=app_settings.root, model_root=workspace.root)
    return app
