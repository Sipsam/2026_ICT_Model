"""Durable image submissions executed by the model API's shared worker."""

from dataclasses import dataclass
import json
import logging
from pathlib import PureWindowsPath
from typing import Callable

from sqlalchemy import insert, select, update

from ..api.errors import APIError
from ..api.visual_app import ImageDetails, ImageUpload, inspect_upload
from ..workspace import digest_json, new_run_id
from .db.models import image, inference, inspection, region, submission
from .identity import Actor
from .repository import audit_event, catalog_ids, json_text
from .schemas import InspectionInput, Submission, now, utc
from .storage import checksum

logger = logging.getLogger("uvicorn.error.ict_application")


@dataclass(frozen=True)
class SubmittedImage:
    metadata: InspectionInput
    upload: ImageUpload
    filename: str | None
    fingerprint: str


def original_filename(value: str | None) -> str | None:
    basename = PureWindowsPath(value or "").name
    return basename[:255] if basename and basename.isprintable() else None


def submission_result(row) -> Submission:
    return Submission.model_validate({**row, "items": json.loads(row["result_json"])})


def persist_item(state, identity, index, submitted, outcome, catalog, bundle_id, started_at, progress, total, actor: Actor):
    source, result = outcome.source, outcome.item
    inspection_id = None
    if source is not None:
        raw = submitted.upload.data
        media_type, suffix = ("image/png", "png") if source.format == "PNG" else ("image/jpeg", "jpg")
        storage_key = f"images/{source.sha256}.{suffix}"
        if checksum(raw) != source.sha256:
            raise APIError("storage_unavailable")
        state.storage.publish(storage_key, "images", raw)
        inspection_id = new_run_id()

    completed = now()
    entry = {"index": index, "inspection_id": inspection_id,
             "error": result.error.model_dump() if result.error else None}
    updated = [*progress, entry]
    with state.db.transaction(write=True) as conn:
        if inspection_id:
            record = result.inspection
            conn.execute(insert(inspection).values(
                id=inspection_id, product_id=catalog[0], process_id=catalog[1],
                inspected_at=utc(submitted.metadata.inspected_at), created_at=completed,
                source_kind="direct_image", source_id=submitted.metadata.source_id,
                submission_id=identity, submission_index=index, created_by=actor.id,
            ))
            conn.execute(insert(image).values(
                inspection_id=inspection_id, storage_key=storage_key, sha256=source.sha256, byte_size=len(raw),
                original_filename=submitted.filename, width=source.width, height=source.height, media_type=media_type,
            ))
            conn.execute(insert(inference).values(
                inspection_id=inspection_id, bundle_id=bundle_id, request_id=result.request_id,
                execution_status=record.execution if record else "failed", ai_judgment=record.state if record else None,
                reason_codes_json=json_text(record.reasons if record else outcome.failure_codes or [result.error.code]),
                evidence_version=record.schema_version if record else None,
                evidence_json=record.model_dump_json() if record else None,
                error_code=result.error.code if result.error else None, started_at=started_at,
                completed_at=completed, elapsed_ms=record.elapsed_ms if record else outcome.elapsed_ms,
            ))
            audit_event(conn, actor, actor.request_id, "inspect", "inspection", inspection_id, {},
                        outcome="failed" if result.error else "success")
            if record:
                for obj in record.objects:
                    x1, y1, x2, y2 = obj.roi["validated_box"]
                    conn.execute(insert(region).values(
                        inspection_id=inspection_id, roi_id=obj.roi["roi_id"], x1=x1, y1=y1, x2=x2, y2=y2,
                        known_defect_type=obj.decision.get("defect_type"),
                        unknown_anomaly=bool(obj.decision.get("unknown_anomaly")),
                    ))
        conn.execute(update(submission).where(submission.c.id == identity).values(
            completed_count=len(updated), updated_at=completed, result_json=json_text(updated),
            state="completed" if len(updated) == total else "running"))
    return updated


def run_submission(state, public, inspector, limit, key, uploads: list[SubmittedImage],
                   actor: Actor, notify: Callable[[Submission | Exception], None]) -> None:
    try:
        fingerprint = digest_json([{
            "sha256": item.fingerprint, "filename": item.filename,
            "metadata": {**item.metadata.model_dump(mode="json"), "inspected_at": utc(item.metadata.inspected_at)},
        } for item in uploads])
        with state.db.transaction(write=True) as conn:
            old = conn.execute(select(submission).where(submission.c.idempotency_key == key)).mappings().one_or_none()
            if old:
                if old["request_sha256"] != fingerprint or old["submitted_by"] != actor.id:
                    raise APIError("idempotency_conflict")
                notify(submission_result(old))
                return
            catalogs = [catalog_ids(conn, (item.metadata.product_code, item.metadata.process_code), active=True)
                        for item in uploads]
            if any(None in pair for pair in catalogs):
                raise APIError("invalid_catalog")
            record = {"id": new_run_id(), "idempotency_key": key, "request_sha256": fingerprint,
                      "state": "running", "submitted_by": actor.id, "item_count": len(uploads), "completed_count": 0,
                      "created_at": now(), "updated_at": now(), "result_json": "[]"}
            conn.execute(insert(submission).values(**record))
            audit_event(conn, actor, actor.request_id, "submit", "inspection_submission", record["id"],
                        {"item_count": len(uploads)})
        identity = record["id"]
        notify(submission_result(record))
    except Exception as exc:
        notify(exc)
        return

    progress = []
    try:
        for index, (item, catalog) in enumerate(zip(uploads, catalogs, strict=True)):
            started_at = now()
            result = inspect_upload(inspector, public, item.upload, limit, index)
            progress = persist_item(state, identity, index, item, result, catalog, public.bundle_id,
                                    started_at, progress, len(uploads), actor)
    except Exception as exc:
        logger.error("Application submission interrupted (%s)", type(exc).__name__)
        try:
            with state.db.transaction(write=True) as conn:
                conn.execute(update(submission).where(submission.c.id == identity).values(
                    state="interrupted", updated_at=now()))
        except Exception as recovery_error:
            logger.error("Cannot record interruption until recovery (%s)", type(recovery_error).__name__)


def image_upload(data, metadata):
    return ImageUpload(ImageDetails(source_id=metadata.source_id, domain=metadata.domain), new_run_id(), data)
