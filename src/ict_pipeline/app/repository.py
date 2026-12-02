"""Shared paged selection, evidence projections, and application record writes."""

from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import UTC, datetime, time, timedelta
import json
from zoneinfo import ZoneInfo

from sqlalchemy import and_, case, exists, func, insert, or_, select, update

from ..api.errors import APIError
from ..workspace import digest_json, new_run_id
from .db.models import DEFECTS, audit, image, import_record, inference, inspection, process, product, region, review
from .identity import Actor
from .schemas import InspectionFilters, now, utc


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def one(conn, table, condition, error="not_found"):
    row = conn.execute(select(table).where(condition)).mappings().one_or_none()
    if row is None:
        raise APIError(error)
    return row


def audit_event(conn, actor: Actor | None, request_id, action, entity_kind, entity_id, details, *, outcome="success"):
    conn.execute(insert(audit).values(
        id=new_run_id(), actor_id=actor.display_name if actor else "system",
        actor_user_id=actor.id if actor else None, actor_role=actor.role if actor else None,
        request_id=request_id, action=action, entity_kind=entity_kind, entity_id=entity_id,
        created_at=now(), outcome=outcome, details_json=json_text(details),
    ))


def catalog_ids(conn, codes, *, active):
    result = []
    for table, code in zip((product, process), codes, strict=True):
        query = select(table.c.id).where(table.c.code == code)
        if active:
            query = query.where(table.c.active.is_(True))
        result.append(conn.scalar(query))
    return tuple(result)


def create_metadata(state, table, payload, actor: Actor):
    stamp = now()
    record = {**payload.model_dump(), "id": new_run_id(), "active": True, "created_at": stamp, "updated_at": stamp}
    with state.db.transaction(write=True) as conn:
        if conn.scalar(select(table.c.id).where(table.c.code == payload.code)):
            raise APIError("code_conflict")
        conn.execute(insert(table).values(**record))
        audit_event(conn, actor, actor.request_id, "create", table.name, record["id"], {})
    return record


def update_metadata(state, table, identity, payload, actor: Actor):
    values = {**payload.model_dump(exclude_unset=True), "updated_at": now()}
    with state.db.transaction(write=True) as conn:
        row = one(conn, table, table.c.id == identity)
        conn.execute(update(table).where(table.c.id == identity).values(**values))
        audit_event(conn, actor, actor.request_id, "update", table.name, identity, {"active": values["active"]} if "active" in values else {})
    return {**row, **values}


def page(conn, query, sort_columns, cursor, limit, scope, *, descending=False, row_key=None):
    digest = digest_json(scope)
    if cursor:
        try:
            fingerprint, keys = json.loads(urlsafe_b64decode(cursor.encode("ascii")))
            if fingerprint != digest or not isinstance(keys, list) or len(keys) != len(sort_columns):
                raise ValueError
            if any(type(value) is not (int if column.name == "revision" else str)
                   for column, value in zip(sort_columns, keys, strict=True)):
                raise ValueError
            clauses = [
                and_(*(other == value for other, value in zip(sort_columns[:i], keys[:i], strict=True)),
                     col < keys[i] if descending else col > keys[i])
                for i, col in enumerate(sort_columns)
            ]
            query = query.where(or_(*clauses))
        except (ValueError, TypeError, UnicodeError):
            raise APIError("invalid_cursor") from None
    query = query.order_by(*(col.desc() if descending else col.asc() for col in sort_columns))
    rows = conn.execute(query.limit(limit + 1)).mappings().all()
    next_cursor = None
    if len(rows) > limit:
        rows = rows[:limit]
        keys = [rows[-1][col.name] for col in sort_columns]
        next_cursor = urlsafe_b64encode(json_text([digest, keys]).encode()).decode()
    return {"items": [row_key(row) for row in rows] if row_key else [dict(row) for row in rows],
            "next_cursor": next_cursor}


i, p, q, a, r, m = inspection.c, product.c, process.c, inference.c, review.c, image.c
review_candidate = review.alias("review_candidate")
latest_revision = select(func.max(review_candidate.c.revision)).where(
    review_candidate.c.inspection_id == i.id).correlate(inspection).scalar_subquery()
display = func.coalesce(r.final_judgment, a.ai_judgment, i.external_judgment,
                        case((a.execution_status == "failed", "inference_failed")))
review_status = case((r.revision.is_not(None), "reviewed"), (i.source_kind == "direct_image", "pending"),
                     else_="optional")
unknown = exists().where(region.c.inspection_id == i.id, region.c.unknown_anomaly.is_(True))
joined = (inspection.join(product, p.id == i.product_id).join(process, q.id == i.process_id)
          .outerjoin(inference, a.inspection_id == i.id).outerjoin(image, m.inspection_id == i.id)
          .outerjoin(review, and_(r.inspection_id == i.id, r.revision == latest_revision)))

BASE = select(
    i.id, i.inspected_at, i.source_kind, i.source_id, i.source_namespace, i.import_job_id, i.created_by,
    p.id.label("product_id"), p.code.label("product_code"), p.name.label("product_name"),
    p.active.label("product_active"), q.id.label("process_id"), q.code.label("process_code"),
    q.name.label("process_name"), q.active.label("process_active"),
    a.ai_judgment, a.execution_status, a.bundle_id, i.external_judgment, i.external_defect_type,
    r.final_judgment.label("human_final_judgment"), r.final_defect_type.label("human_final_defect_type"),
    func.coalesce(r.revision, 0).label("review_revision"), review_status.label("review_status"),
    display.label("display_judgment"), unknown.label("unknown_anomaly"),
    m.inspection_id.is_not(None).label("image_available"),
).select_from(joined)


def filtered(filters: InspectionFilters, timezone: str):
    zone = ZoneInfo(timezone)
    today = datetime.now(zone).date()
    try:
        end = filters.to or datetime.combine(today + timedelta(days=1), time.min, zone)
        start = filters.from_ or datetime.combine(end.astimezone(zone).date() - timedelta(days=30), time.min, zone)
        if end.astimezone(UTC) <= start.astimezone(UTC) or (
                end.astimezone(zone).date() - start.astimezone(zone).date()).days > 366:
            raise ValueError
        from_stamp, to_stamp = utc(start), utc(end)
    except (ValueError, OverflowError):
        raise APIError("invalid_date_range") from None
    query = BASE.where(i.inspected_at >= from_stamp, i.inspected_at < to_stamp)
    for column, field in (
        (p.code, "product_code"), (q.code, "process_code"), (display, "judgment"),
        (review_status, "review_status"), (i.source_kind, "source_kind"), (a.ai_judgment, "ai_judgment"),
        (r.final_judgment, "final_judgment"), (a.execution_status, "execution_status"), (a.bundle_id, "bundle_id"),
    ):
        if (value := getattr(filters, field)) is not None:
            query = query.where(column == value)
    defect = filters.defect_type
    if defect == "unknown_anomaly":
        query = query.where(unknown)
    elif defect is not None:
        applicable = case((r.revision.is_not(None), r.final_defect_type),
                          (i.source_kind == "spreadsheet", i.external_defect_type))
        direct = and_(r.revision.is_(None), i.source_kind == "direct_image")
        has_type = exists().where(region.c.inspection_id == i.id, region.c.known_defect_type.is_not(None))
        if defect == "unspecified":
            query = query.where(display == "defective", applicable.is_(None), or_(~direct, ~has_type))
        else:
            has_defect = exists().where(region.c.inspection_id == i.id, region.c.known_defect_type == defect)
            query = query.where(display == "defective", or_(applicable == defect, and_(direct, has_defect)))
    scope = filters.model_dump(mode="json", exclude={"cursor", "limit", "from_", "to"})
    return query.cte("filtered"), {**scope, "from": from_stamp, "to": to_stamp}


def with_types(base):
    types = select(func.group_concat(func.distinct(region.c.known_defect_type))).where(
        region.c.inspection_id == base.c.id).scalar_subquery()
    return select(base, types.label("ai_types"))


def summary(row):
    ai_types = (row["ai_types"] or "").split(",")
    return {
        **row, "ai_defect_types": [defect for defect in DEFECTS if defect in ai_types],
        **{key: {field: row[f"{key}_{field}"] for field in ("id", "code", "name", "active")}
           for key in ("product", "process")},
    }


def detail(conn, identity):
    base = BASE.where(i.id == identity).cte("selected_inspection")
    row = conn.execute(with_types(base)).mappings().one_or_none()
    if row is None:
        raise APIError("inspection_not_found")
    descriptor = conn.execute(select(image).where(m.inspection_id == identity)).mappings().one_or_none()
    evidence = conn.execute(select(inference).where(a.inspection_id == identity)).mappings().one_or_none()
    latest = conn.execute(select(review).where(r.inspection_id == identity, r.revision == row["review_revision"])
                          ).mappings().one_or_none()
    origin = None
    if row["import_job_id"]:
        imported = one(conn, import_record, and_(
            import_record.c.inspection_id == identity, import_record.c.job_id == row["import_job_id"],
            import_record.c.outcome == "imported"))
        origin = {"job_id": row["import_job_id"], "source_namespace": row["source_namespace"],
                  "row_number": imported["row_number"], "original_values": json.loads(imported["original_json"])}
    return {
        **summary(row), "image": {**descriptor, "url": f"/api/v1/inspections/{identity}/image"} if descriptor else None,
        "ai_evidence": json.loads(evidence["evidence_json"]) if evidence and evidence["evidence_json"] else None,
        "inference_error": APIError(evidence["error_code"]).info if evidence and evidence["error_code"] else None,
        "inference_reason_codes": json.loads(evidence["reason_codes_json"]) if evidence else [],
        "inference_elapsed_ms": evidence["elapsed_ms"] if evidence else None,
        "latest_review": dict(latest) if latest else None, "import_origin": origin,
    }


def add_review(state, identity, payload, actor: Actor):
    with state.db.transaction(write=True) as conn:
        row = detail(conn, identity)
        revision = row["review_revision"]
        if payload.expected_revision != revision:
            raise APIError("review_conflict")
        original = row["ai_judgment"] or row["external_judgment"] or row["display_judgment"]
        types = row["ai_defect_types"] if row["source_kind"] == "direct_image" else [
            row["external_defect_type"]] if row["external_defect_type"] else []
        final_types = [payload.final_defect_type] if payload.final_defect_type else []
        if (original != payload.final_judgment or types != final_types) and not payload.note:
            raise APIError("review_note_required")
        record = {
            **payload.model_dump(exclude={"expected_revision"}), "inspection_id": identity,
            "revision": revision + 1, "reviewer_id": actor.display_name, "reviewed_at": now(),
            "reviewer_user_id": actor.id, "previous_revision": revision or None,
        }
        conn.execute(insert(review).values(**record))
        audit_event(conn, actor, actor.request_id, "review_revision" if revision else "review", "inspection", identity,
                    {"revision": revision + 1})
    return record
