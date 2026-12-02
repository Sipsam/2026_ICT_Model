"""Database aggregates and filtered one-row-per-inspection exports."""

import csv
import io
from datetime import UTC, datetime, timedelta
from tempfile import SpooledTemporaryFile
from unicodedata import normalize
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from sqlalchemy import and_, case, func, select

from ..api.errors import APIError
from .db.models import DEFECTS, region
from .repository import summary, with_types
from .schemas import now

LABELS = ("냉납", "위치이탈", "쇼트", "부품 누락", "툼스톤")
EXPORT_COLUMNS = (
    "inspection_id", "product_code", "inspected_at", "process_code", "source_kind", "source_id",
    "ai_judgment", "ai_defect_types", "unknown_anomaly", "execution_status", "bundle_id",
    "external_judgment", "external_defect_type", "human_final_judgment", "human_final_defect_type",
    "review_status", "review_revision", "display_judgment", "exported_at",
)


def _count_if(condition):
    return func.count(case((condition, 1)))


def _counts(c):
    return (
        func.count().label("total"),
        _count_if(c.display_judgment == "normal").label("normal"),
        _count_if(c.display_judgment == "defective").label("defective"),
        _count_if(c.display_judgment == "review_required").label("review_required"),
        _count_if(c.display_judgment == "inference_failed").label("inference_failed"),
        _count_if(c.review_status == "pending").label("review_backlog"),
    )


def _kpis(conn, base):
    c = base.c
    possible = and_(c.source_kind == "direct_image", c.execution_status == "complete",
                    c.ai_judgment.in_(("normal", "defective")), c.human_final_judgment.in_(("normal", "defective")))
    row = conn.execute(select(
        *_counts(c), _count_if(possible).label("denominator"),
        _count_if(and_(possible, c.ai_judgment == c.human_final_judgment)).label("numerator"),
        _count_if(and_(c.review_status == "pending", c.display_judgment.in_(("review_required", "inference_failed"))))
        .label("needs_review"),
    ).select_from(base)).mappings().one()
    num, den = row["numerator"], row["denominator"]
    states = {}
    for key, column, values in (
        ("ai_counts", c.ai_judgment, ("normal", "defective", "review_required", "inference_failed")),
        ("human_counts", c.human_final_judgment, ("normal", "defective")),
    ):
        counts = dict(conn.execute(select(column, func.count()).group_by(column)).tuples().all())
        states[key] = {value: counts.get(value, 0) for value in values}
    return {**row, **states, "review_required": row["needs_review"],
            "ai_human_agreement": {"numerator": num, "denominator": den, "sample_count": den,
                                   "rate": num / den if den else None}}


def _types(base):
    c = base.c
    displayed = case((c.review_revision > 0, c.human_final_defect_type), else_=c.external_defect_type)
    stored = select(c.id, displayed.label("defect_type")).where(c.display_judgment == "defective",
                                                               displayed.is_not(None))
    inferred = (select(c.id, region.c.known_defect_type.label("defect_type"))
                .join(region, region.c.inspection_id == c.id)
                .where(c.display_judgment == "defective", c.review_revision == 0,
                       c.source_kind == "direct_image", region.c.known_defect_type.is_not(None)))
    return stored.union(inferred).cte("inspection_types")


def distribution(conn, base):
    types = _types(base)
    counts = dict(conn.execute(select(types.c.defect_type, func.count()).group_by(types.c.defect_type)).tuples().all())
    occurrence = sum(counts.values())
    c = base.c
    return {
        "types": [
            {"code": defect, "name": label, "count": counts.get(defect, 0),
             "proportion": counts.get(defect, 0) / occurrence if occurrence else None}
            for defect, label in zip(DEFECTS, LABELS, strict=True)
        ],
        "occurrence_count": occurrence,
        "unknown_anomaly_inspection_count": conn.scalar(select(_count_if(c.unknown_anomaly)).select_from(base)),
        "untyped_inspection_count": conn.scalar(select(func.count()).select_from(base).where(
            c.display_judgment == "defective", c.id.not_in(select(types.c.id)))),
        "known_defect_region_count": conn.scalar(select(func.count()).select_from(
            region.join(base, region.c.inspection_id == c.id)).where(region.c.known_defect_type.is_not(None))),
    }


def _dates(conn, base, scope, timezone):
    date_col = func.ict_local_date(base.c.inspected_at).label("date")
    daily = {row["date"]: dict(row) for row in conn.execute(select(date_col, *_counts(base.c))
                                                           .group_by(date_col)).mappings()}
    zone = ZoneInfo(timezone)
    first = datetime.fromisoformat(scope["from"]).astimezone(zone).date()
    last = (datetime.fromisoformat(scope["to"]).astimezone(UTC) -
            timedelta(microseconds=1)).astimezone(zone).date()
    result = []
    for offset in range((last - first).days + 1):
        day = (first + timedelta(days=offset)).isoformat()
        result.append(daily.get(day, {"date": day, "total": 0, "normal": 0, "defective": 0,
                                      "review_required": 0, "inference_failed": 0}))
    return result


def dashboard(conn, base, scope, timezone):
    dist = distribution(conn, base)
    query = with_types(base).order_by(base.c.inspected_at.desc(), base.c.id.desc()).limit(10)
    return {"summary": _kpis(conn, base), "distribution": dist,
            "recent_inspections": [summary(row) for row in conn.execute(query.where(base.c.image_available)).mappings()],
            "recent_history": [summary(row) for row in conn.execute(query).mappings()],
            "trend": _dates(conn, base, scope, timezone),
            "top_defects": sorted(dist["types"], key=lambda item: -item["count"])[:5]}


def analytics(conn, base, scope, timezone):
    c = base.c
    types = _types(base)
    date_col = func.ict_local_date(c.inspected_at).label("date")
    query = (select(c.product_code, c.process_code, types.c.defect_type, date_col, func.count().label("count"))
             .join_from(base, types, types.c.id == c.id)
             .group_by(c.product_code, c.process_code, types.c.defect_type, date_col)
             .order_by(date_col, c.product_code, c.process_code, types.c.defect_type))
    repeated = {}
    trend = {}
    for row in conn.execute(query).mappings():
        key = row["product_code"], row["process_code"], row["defect_type"]
        entry = repeated.setdefault(key, {"product_code": key[0], "process_code": key[1], "defect_type": key[2],
                                          "occurrence_count": 0, "occurrence_days": 0, "days": []})
        day = {"date": row["date"], "defect_type": key[2], "count": row["count"]}
        entry["occurrence_count"] += row["count"]
        entry["occurrence_days"] += 1
        entry["last_occurrence"] = row["date"]
        entry["days"].append(day)
        trend_key = row["date"], key[2]
        trend[trend_key] = trend.get(trend_key, 0) + row["count"]
    volume = _dates(conn, base, scope, timezone)
    stats = _kpis(conn, base)
    groups = {}
    for key, col in (("by_product", c.product_code), ("by_process", c.process_code)):
        groups[key] = [dict(row) for row in conn.execute(
            select(col.label("code"), *_counts(c)).group_by(col).order_by(col)).mappings()]
    return {**groups, "volume": volume, "review_backlog": stats["review_backlog"],
            "ai_human_agreement": stats["ai_human_agreement"],
            "recurrence": sorted(repeated.values(), key=lambda row: (
                -row["occurrence_count"], row["product_code"], row["process_code"], DEFECTS.index(row["defect_type"]))),
            "defect_trend": [{"date": day["date"], "defect_type": defect,
                              "count": trend.get((day["date"], defect), 0)} for day in volume for defect in DEFECTS]}


def _csv_cell(value):
    if not isinstance(value, str):
        return value
    normalized = normalize("NFKC", value)
    stripped = normalized.lstrip()
    if ((stripped and stripped[0] in "=+-@") or any(ord(char) < 32 or 127 <= ord(char) < 160 for char in value)
            or (stripped and not stripped[0].isprintable())):
        return "'" + value
    return value


def _export_rows(conn, base):
    stamp = now()
    query = with_types(base).order_by(base.c.inspected_at.desc(), base.c.id.desc())
    for row in conn.execute(query).mappings():
        values = {**row, "inspection_id": row["id"], "exported_at": stamp,
                  "ai_defect_types": "|".join(summary(row)["ai_defect_types"])}
        yield [values[column] for column in EXPORT_COLUMNS]


def export(conn, base, extension, max_rows):
    if conn.scalar(select(func.count()).select_from(base)) > max_rows:
        raise APIError("export_limit")
    stream = SpooledTemporaryFile(max_size=2 * 1024**2, mode="w+b")
    try:
        rows = _export_rows(conn, base)
        if extension == "csv":
            wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
            try:
                writer = csv.writer(wrapper)
                writer.writerow(EXPORT_COLUMNS)
                writer.writerows([_csv_cell(value) for value in row] for row in rows)
                wrapper.flush()
            finally:
                wrapper.detach()
        else:
            workbook = Workbook(write_only=True)
            try:
                sheet = workbook.create_sheet("Inspections")
                sheet.append(EXPORT_COLUMNS)
                for row in rows:
                    cells = []
                    for value in row:
                        cell = WriteOnlyCell(sheet, value)
                        if isinstance(value, str):
                            cell.data_type = "s"
                        cells.append(cell)
                    sheet.append(cells)
                workbook.save(stream)
            finally:
                workbook.close()
        stream.seek(0)
        return stream
    except BaseException:
        stream.close()
        raise
