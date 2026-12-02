"""Persistent application API mounted in the existing model service."""

import asyncio
import hashlib
from contextlib import asynccontextmanager
from pathlib import PureWindowsPath
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.responses import StreamingResponse
from starlette.requests import ClientDisconnect

from ..api.errors import APIError
from ..api.schemas import ErrorResponse
from ..api.uploads import read_form
from ..api.visual_app import read_image_upload
from . import imports, reporting, repository
from .db.models import image, inspection, job, process, product, review, submission
from .schemas import (
    Analytics, Dashboard, Distribution, ImportCommit, ImportJob, ImportMapping, ImportPreview, ImportResult,
    InspectionDetail, InspectionInput, InspectionFilters, InspectionPageFilters, InspectionSummary, Metadata, MetadataInput,
    MetadataPatch, Page, Review, ReviewInput, Submission, SubmissionInput, SystemInfo,
)
from .storage import checksum
from .submissions import SubmittedImage, image_upload, original_filename, run_submission, submission_result

KeyHeader = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]
Cursor = Annotated[str | None, Query(max_length=512)]
Limit = Annotated[int | None, Query(ge=1, le=100)]
EXPORT_MEDIA = {"csv": "text/csv; charset=utf-8",
                "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


class LimitedJSONRequest(Request):
    body_limit = 128 * 1024

    async def stream(self):
        size = 0
        async with asyncio.timeout(15):
            async for chunk in super().stream():
                size += len(chunk)
                if size > self.body_limit:
                    raise APIError("request_too_large")
                yield chunk


class ApplicationRoute(APIRoute):
    body_limit = LimitedJSONRequest.body_limit

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def guarded(request: Request):
            if self.body_field is None:
                return await handle(request)
            bounded = LimitedJSONRequest(request.scope, request.receive)
            bounded.body_limit = self.body_limit
            try:
                await bounded.body()
            except TimeoutError:
                raise APIError("upload_timeout") from None
            except ClientDisconnect:
                raise APIError("invalid_request") from None
            return await handle(bounded)

        return guarded


def _key(request, value):
    if len(request.headers.getlist("idempotency-key")) != 1:
        raise APIError("invalid_request")
    return value


def _multipart(field, *, details=None):
    binary = {"type": "string", "format": "binary"}
    properties = {field: binary}
    if details is not None:
        properties[field] = {"type": "array", "items": binary, "minItems": 1, "maxItems": details}
        properties["details"] = {"type": "string", "contentMediaType": "application/json",
                                 "description": "JSON object with items in image upload order.",
                                 "contentSchema": {"type": "object", "required": ["items"], "properties": {
                                     "items": {"type": "array", "minItems": 1, "maxItems": details,
                                               "items": InspectionInput.model_json_schema()},
                                 }}}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": list(properties), "properties": properties,
    }}}}}


def _metadata_routes(router, route, table, settings):
    # Both catalogs share the same contract and database operations.
    route = "/" + route

    @router.get(route, name=f"list_{table.name}")
    def list_metadata(request: Request, active: bool | None = None, cursor: Cursor = None,
                      limit: Limit = None) -> Page[Metadata]:
        query = select(table)
        if active is not None:
            query = query.where(table.c.active == active)
        with request.app.state.application.db.transaction() as conn:
            return repository.page(conn, query, (table.c.code, table.c.id), cursor, limit or settings.page_size,
                                   {"table": table.name, "active": active})

    @router.post(route, status_code=201, name=f"create_{table.name}")
    def create(request: Request, payload: MetadataInput) -> Metadata:
        return repository.create_metadata(request.app.state.application, table, payload, request.state.actor)

    @router.get(route + "/{id}", name=f"get_{table.name}")
    def get(request: Request, id: UUID) -> Metadata:
        with request.app.state.application.db.transaction() as conn:
            return dict(repository.one(conn, table, table.c.id == str(id)))

    @router.patch(route + "/{id}", name=f"update_{table.name}")
    def patch(request: Request, id: UUID, payload: MetadataPatch) -> Metadata:
        return repository.update_metadata(request.app.state.application, table, str(id), payload,
                                          request.state.actor)


async def _read_submission(request, limits, max_bytes):
    form = await read_form(request, limits, limits.max_batch_size)
    try:
        files = form.getlist("images")
        details = form.getlist("details")
        if (set(form) != {"images", "details"} or not files or any(not isinstance(f, UploadFile) for f in files)
                or len(details) != 1 or not isinstance(details[0], str)):
            raise APIError("malformed_request")
        metadata = SubmissionInput.model_validate_json(details[0]).items
        if len(metadata) != len(files):
            raise APIError("invalid_request")
        result = []
        for file, item in zip(files, metadata, strict=True):
            data = await read_image_upload(file, max_bytes)
            if isinstance(data, APIError):
                digest = hashlib.sha256()
                await file.seek(0)
                while chunk := await file.read(64 * 1024):
                    digest.update(chunk)
                fingerprint = digest.hexdigest()
            else:
                fingerprint = checksum(data)
            result.append(SubmittedImage(item, image_upload(data, item), original_filename(file.filename), fingerprint))
        return result
    finally:
        await form.close()


def install_routes(app, settings, limits):
    spreadsheet_slot = asyncio.Lock()

    @asynccontextmanager
    async def spreadsheet_operation():
        if spreadsheet_slot.locked():
            raise APIError("import_busy")
        async with spreadsheet_slot:
            yield

    router = APIRouter(prefix="/api/v1", route_class=ApplicationRoute,
                       responses={code: {"model": ErrorResponse}
                                  for code in (400, 401, 403, 404, 408, 409, 410, 413, 415, 422, 429, 500, 503)})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return APIError("invalid_request").response(request.state.request_id)

    @app.exception_handler(OSError)
    @app.exception_handler(OperationalError)
    async def database_error(request: Request, exc: OperationalError | OSError):
        return APIError("storage_unavailable").response(request.state.request_id)

    _metadata_routes(router, "products", product, settings)
    _metadata_routes(router, "processes", process, settings)

    @router.post("/inspection-submissions", status_code=202, openapi_extra=_multipart("images", details=limits.max_batch_size))
    async def submit(request: Request, response: Response, idempotency_key: KeyHeader) -> Submission:
        key = _key(request, idempotency_key)
        active = app.state.active
        if active is None:
            raise APIError(app.state.startup_error)
        admission = app.state.admission
        with admission.reserve():
            public, inspector = active
            uploads = await _read_submission(request, limits, inspector.config.profile.max_bytes)
            loop = asyncio.get_running_loop()
            accepted = loop.create_future()
            admission.start(run_submission, app.state.application, public, inspector, limits.max_dimension,
                            key, uploads, request.state.actor, lambda value: loop.call_soon_threadsafe(accepted.set_result, value))
            result = await asyncio.shield(accepted)
        if isinstance(result, Exception):
            raise result
        response.headers["Location"] = f"/api/v1/inspection-submissions/{result.id}"
        return result

    @router.get("/inspection-submissions/{id}")
    def submission_status(request: Request, id: UUID) -> Submission:
        with request.app.state.application.db.transaction() as conn:
            return submission_result(repository.one(conn, submission, submission.c.id == str(id)))

    @router.get("/inspections")
    def list_inspections(request: Request, filters: Annotated[InspectionPageFilters, Query()]) -> Page[InspectionSummary]:
        base, scope = repository.filtered(filters, settings.timezone)
        with request.app.state.application.db.transaction() as conn:
            return repository.page(conn, repository.with_types(base), (base.c.inspected_at, base.c.id),
                                   filters.cursor, filters.limit or settings.page_size, scope,
                                   descending=True, row_key=repository.summary)

    @router.get("/inspections/{id}")
    def inspection_detail(request: Request, id: UUID) -> InspectionDetail:
        with request.app.state.application.db.transaction() as conn:
            return repository.detail(conn, str(id))

    @router.get("/inspections/{id}/image", response_class=Response, responses={200: {"content": {
        "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
        "image/png": {"schema": {"type": "string", "format": "binary"}},
    }}})
    def get_image(request: Request, id: UUID) -> Response:
        state = request.app.state.application
        with state.db.transaction() as conn:
            record = repository.one(conn, image, image.c.inspection_id == str(id), "inspection_image_unavailable")
        data = state.storage.read(record["storage_key"], "images", record["sha256"], record["byte_size"])
        return Response(data, media_type=record["media_type"], headers={"X-Content-Type-Options": "nosniff"})

    @router.get("/inspections/{id}/reviews")
    def list_reviews(request: Request, id: UUID, cursor: Cursor = None, limit: Limit = None) -> Page[Review]:
        with request.app.state.application.db.transaction() as conn:
            repository.one(conn, inspection, inspection.c.id == str(id), "inspection_not_found")
            return repository.page(conn, select(review).where(review.c.inspection_id == str(id)),
                                   (review.c.revision,), cursor, limit or settings.page_size,
                                   {"inspection_id": str(id)}, descending=True)

    @router.post("/inspections/{id}/reviews", status_code=201)
    def review_inspection(request: Request, id: UUID, payload: ReviewInput) -> Review:
        return repository.add_review(request.app.state.application, str(id), payload, request.state.actor)

    @router.post("/imports", status_code=201, openapi_extra=_multipart("file"))
    async def create_import(request: Request, idempotency_key: KeyHeader) -> ImportJob:
        async with spreadsheet_operation():
            return await _create_import(request, _key(request, idempotency_key))

    async def _create_import(request, key):
        form = await read_form(request, settings, 1)
        try:
            files = form.getlist("file")
            if set(form) != {"file"} or len(files) != 1 or not isinstance(files[0], UploadFile):
                raise APIError("malformed_request")
            file = files[0]
            extension = PureWindowsPath(file.filename or "").suffix.lower().lstrip(".")
            if extension not in {"csv", "xlsx"}:
                raise APIError("unsupported_spreadsheet")
            data = await file.read(settings.import_bytes + 1)
        finally:
            await form.close()
        if len(data) > settings.import_bytes:
            raise APIError("request_too_large")
        return await run_in_threadpool(imports.upload_import, request.app.state.application, data, extension, key, request.state.actor)

    @router.get("/imports/{id}")
    def get_import(request: Request, id: UUID) -> ImportJob:
        with request.app.state.application.db.transaction() as conn:
            row = repository.one(conn, job, job.c.id == str(id))
            imports.ensure_live(row)
            return imports.describe(row)

    @router.post("/imports/{id}/preview")
    async def preview(request: Request, id: UUID, mapping: ImportMapping) -> ImportPreview:
        async with spreadsheet_operation():
            return await run_in_threadpool(imports.preview_import, request.app.state.application, str(id), mapping)

    @router.post("/imports/{id}/commit")
    async def commit(request: Request, id: UUID, payload: ImportCommit) -> ImportResult:
        async with spreadsheet_operation():
            return await run_in_threadpool(imports.commit_import, request.app.state.application,
                                           str(id), payload, request.state.actor)

    @router.get("/dashboard")
    def dashboard(request: Request, filters: Annotated[InspectionFilters, Query()]) -> Dashboard:
        base, scope = repository.filtered(filters, settings.timezone)
        with request.app.state.application.db.transaction() as conn:
            return reporting.dashboard(conn, base, scope, settings.timezone)

    @router.get("/defect-types")
    def defect_types(request: Request, filters: Annotated[InspectionFilters, Query()]) -> Distribution:
        base, _ = repository.filtered(filters, settings.timezone)
        with request.app.state.application.db.transaction() as conn:
            return reporting.distribution(conn, base)

    @router.get("/analytics")
    def analytics(request: Request, filters: Annotated[InspectionFilters, Query()]) -> Analytics:
        base, scope = repository.filtered(filters, settings.timezone)
        with request.app.state.application.db.transaction() as conn:
            return reporting.analytics(conn, base, scope, settings.timezone)

    def add_export(extension):
        media_type = EXPORT_MEDIA[extension]

        @router.get(f"/exports/inspections.{extension}", name=f"export_{extension}", response_class=StreamingResponse,
                    responses={200: {"content": {media_type: {"schema": {"type": "string", "format": "binary"}}}}})
        def download(request: Request, filters: Annotated[InspectionFilters, Query()]) -> StreamingResponse:
            base, _ = repository.filtered(filters, settings.timezone)
            with request.app.state.application.db.transaction() as conn:
                stream = reporting.export(conn, base, extension, settings.export_rows)

            actor = request.state.actor
            try:
                with request.app.state.application.db.transaction(write=True) as conn:
                    repository.audit_event(conn, actor, actor.request_id, "export", "inspection", "-",
                                           {"format": extension})
            except Exception:
                stream.close()
                raise

            def chunks():
                try:
                    while chunk := stream.read(64 * 1024):
                        yield chunk
                finally:
                    stream.close()

            return StreamingResponse(chunks(), media_type=media_type, background=BackgroundTask(stream.close),
                                     headers={"Content-Disposition": f'attachment; filename="inspections.{extension}"',
                                              "X-Content-Type-Options": "nosniff"})

    for extension in EXPORT_MEDIA:
        add_export(extension)

    @router.get("/system")
    async def system() -> SystemInfo:
        state, active = app.state.application, app.state.active
        bundle = active[0] if active else None
        return {
            "app_version": app.version, "database": {"status": "ready", "revision": state.revision},
            "storage": {"status": "ready"}, "timezone": settings.timezone,
            "model": {"status": "ready" if bundle else "not_ready", "bundle_id": bundle.bundle_id if bundle else None,
                      "error": app.state.startup_error, "redistribution_verified": bundle.redistribution_verified
                      if bundle else None},
            "limits": {**limits.model_dump(), "max_image_bytes": active[1].config.profile.max_bytes if active else 0,
                       "max_image_pixels": active[1].config.profile.max_pixels if active else 0,
                       "import_bytes": settings.import_bytes, "import_rows": settings.import_rows,
                       "import_timeout_seconds": settings.upload_timeout_seconds, "import_columns": imports.MAX_COLUMNS,
                       "import_sheets": imports.MAX_SHEETS, "import_cell_bytes": imports.MAX_CELL_BYTES,
                       "export_rows": settings.export_rows, "page_size": settings.page_size},
        }

    app.include_router(router)
