"""Bounded spreadsheet parsing and atomic, idempotent import confirmation."""

import csv
import io
import json
import logging
import re
import stat
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

from defusedxml import ElementTree
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from sqlalchemy import insert, select, update
from sqlalchemy.exc import OperationalError

from ..api.errors import APIError
from ..workspace import digest_json, new_run_id
from .db.models import import_record, inspection, job, process, product
from .identity import Actor
from .repository import audit_event, json_text, one
from .schemas import ImportMapping, code, external_id, now, utc
from .settings import reject_link
from .storage import checksum

logger = logging.getLogger("uvicorn.error.ict_application")

MAX_COLUMNS = 64
MAX_SHEETS = 16
MAX_CELL_BYTES = 4096
SAMPLE_ROWS = 20
MAX_ERRORS = 100
MAX_ZIP_BYTES = 100 * 1024**2
MAX_TEXT_BYTES = 16 * 1024**2
CSV_SHEET = "CSV"
LOCAL_ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?")


@dataclass(frozen=True)
class Sheet:
    name: str
    columns: list[str]
    rows: list[tuple[int, list[str | None]]]

    def preview(self):
        return {"name": self.name, "columns": self.columns,
                "sample_rows": [row for _, row in self.rows[:SAMPLE_ROWS]]}


def _cells(values):
    if len(values) > MAX_COLUMNS:
        raise APIError("spreadsheet_limit")
    result = []
    for value in values:
        value = str(value) if value is not None else None
        if value is not None and len(value.encode("utf-8")) > MAX_CELL_BYTES:
            raise APIError("spreadsheet_limit")
        result.append(value)
    return result


def _sheet(name, rows, max_rows, budget, *, empty_allowed=False):
    header = None
    records = []
    for number, values in rows:
        if number > max_rows + 1:
            raise APIError("spreadsheet_limit")
        cells = _cells(values)
        budget[0] -= sum(len(value.encode("utf-8")) for value in cells if value is not None)
        if budget[0] < 0:
            raise APIError("spreadsheet_limit")
        if header is None:
            header = [value or "" for value in cells]
            if not any(value.strip() for value in header):
                if not empty_allowed:
                    raise APIError("invalid_spreadsheet")
                header = []
        elif any(value is not None and value.strip() for value in cells):
            if not header:
                raise APIError("invalid_spreadsheet")
            if len(cells) > len(header) and any(value not in (None, "") for value in cells[len(header):]):
                raise APIError("invalid_spreadsheet")
            records.append((number, cells[:len(header)] + [None] * max(0, len(header) - len(cells))))
    if header is None and not empty_allowed:
        raise APIError("invalid_spreadsheet")
    return Sheet(name, header or [], records)


class ExpansionBudget:
    def __init__(self):
        self.remaining = MAX_ZIP_BYTES

    def read(self, stream, size):
        data = stream.read(size)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise APIError("spreadsheet_limit")
        return data


def _check_xlsx(data, max_rows):
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 256 or sum(item.file_size for item in entries) > MAX_ZIP_BYTES:
            raise APIError("spreadsheet_limit")
        seen = set()
        budget = ExpansionBudget()
        for entry in entries:
            name = entry.filename.casefold()
            path = PurePosixPath(name)
            if (name in seen or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                    or entry.flag_bits & 1 or stat.S_ISLNK(entry.external_attr >> 16)):
                raise APIError("invalid_spreadsheet")
            seen.add(name)
            if "vbaproject" in name or "externallinks/" in name or "macrosheets/" in name:
                raise APIError("unsupported_spreadsheet")
            with archive.open(entry) as stream:
                if name.endswith((".xml", ".rels")):
                    _check_xml(stream, budget, max_rows)
                else:
                    while budget.read(stream, 64 * 1024):
                        pass


def _check_xml(stream, budget, max_rows):
    class BoundedXML:
        def read(self, size):
            return budget.read(stream, size)

    ancestors = []
    last_row = 0
    is_worksheet = False
    for event, node in ElementTree.iterparse(BoundedXML(), events=("start", "end"),
                                             forbid_dtd=True, forbid_entities=True, forbid_external=True):
        if event == "end":
            ancestors.pop()
            if ancestors:
                ancestors[-1].remove(node)
            node.clear()
            continue
        ancestors.append(node)
        tag = node.tag.rsplit("}", 1)[-1]
        if len(ancestors) > 64:
            raise APIError("spreadsheet_limit")
        if tag == "Relationship":
            if node.get("TargetMode", "").casefold() == "external":
                raise APIError("unsupported_spreadsheet")
            package_type = node.get("Type", "").rsplit("/", 1)[-1]
            if package_type in {"worksheet", "officeDocument", "sharedStrings", "styles", "theme"} and not (
                    node.get("Target", "").casefold().endswith(".xml")):
                raise APIError("invalid_spreadsheet")
        if "macroenabled" in node.get("ContentType", "").casefold():
            raise APIError("unsupported_spreadsheet")
        if tag == "worksheet":
            is_worksheet = True
        if tag in {"f", "formula", "formula1", "formula2"}:
            raise APIError("spreadsheet_formula")
        if is_worksheet and tag == "row":
            number = int(node.get("r", last_row + 1))
            if number > max_rows + 1:
                raise APIError("spreadsheet_limit")
            if number <= last_row:
                raise APIError("invalid_spreadsheet")
            last_row = number
        if is_worksheet and tag == "c" and (coord := node.get("r")):
            if not re.fullmatch(r"[A-Z]{1,2}[1-9][0-9]{0,4}", coord):
                raise APIError("spreadsheet_limit")
            letters = coord.rstrip("0123456789")
            column = 0
            for letter in letters:
                column = column * 26 + ord(letter) - 64
            if column > MAX_COLUMNS or int(coord[len(letters):]) != last_row:
                raise APIError("spreadsheet_limit")

def parse(data, extension, max_rows):
    if not data:
        raise APIError("invalid_spreadsheet")
    budget = [MAX_TEXT_BYTES]
    if extension == "csv":
        try:
            content = data.decode("utf-8-sig")
            if "\0" in content:
                raise ValueError
            reader = csv.reader(io.StringIO(content, newline=""), strict=True)
            return [_sheet(CSV_SHEET, enumerate(reader, 1), max_rows, budget)]
        except (UnicodeError, ValueError, csv.Error):
            raise APIError("invalid_spreadsheet") from None
    try:
        _check_xlsx(data, max_rows)
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=False, keep_links=False, keep_vba=False)
        try:
            if not 1 <= len(book.worksheets) <= MAX_SHEETS or len(book.worksheets) != len(book.sheetnames):
                raise APIError("spreadsheet_limit")
            sheets = []
            row_budget = max_rows
            for worksheet in book.worksheets:
                worksheet.reset_dimensions()
                sheet = _sheet(worksheet.title, enumerate(worksheet.values, 1), max_rows, budget, empty_allowed=True)
                row_budget -= len(sheet.rows)
                if row_budget < 0:
                    raise APIError("spreadsheet_limit")
                sheets.append(sheet)
            return sheets
        finally:
            book.close()
    except APIError:
        raise
    except (BadZipFile, InvalidFileException, ValueError, TypeError, KeyError, IndexError, AttributeError,
            SyntaxError, OSError, RuntimeError, OverflowError):
        raise APIError("invalid_spreadsheet") from None


def describe(row):
    return {**row, "sheets": json.loads(row["sheets_json"]),
            "result": json.loads(row["summary_json"]) if row["summary_json"] else None}


def ensure_live(row):
    if row["status"] == "expired" or (row["status"] != "committed" and row["expires_at"] <= now()):
        raise APIError("import_expired")


def reap_imports(state):
    with state.db.transaction(write=True) as conn:
        conn.execute(update(job).where(job.c.status.in_(("uploaded", "previewed")), job.c.expires_at <= now())
                     .values(status="expired"))
        terminal = conn.execute(select(job.c.id, job.c.storage_key)
                                .where(job.c.status.in_(("committed", "expired")), job.c.storage_key.is_not(None))
                                ).mappings().all()
    for row in terminal:
        try:
            state.storage.path(row["storage_key"], "staging").unlink(missing_ok=True)
        except (ValueError, OSError):
            continue
        with state.db.transaction(write=True) as conn:
            conn.execute(update(job).where(job.c.id == row["id"]).values(storage_key=None))


def recover_staging(state):
    # Startup holds the root lock before accepting requests, so no upload
    # can be between file publication and the transaction that references it.
    with state.db.transaction() as conn:
        referenced = set(conn.scalars(select(job.c.storage_key).where(job.c.storage_key.is_not(None))))
    for path in (state.settings.root / "staging").iterdir():
        key = f"staging/{path.name}"
        if key in referenced:
            continue
        try:
            if re.fullmatch(r"\.pending-[a-z0-9_]{8}", path.name):
                reject_link(path)
            else:
                state.storage.path(key, "staging")
            if path.is_file():
                path.unlink(missing_ok=True)
        except (OSError, ValueError):
            continue


def upload_import(state, data, extension, key, actor: Actor):
    fingerprint = checksum(data)

    def existing(conn):
        row = conn.execute(select(job).where(job.c.idempotency_key == key)).mappings().one_or_none()
        if row:
            if (row["upload_sha256"] != fingerprint or row["format"] != extension
                    or row["uploaded_by"] != actor.id):
                raise APIError("idempotency_conflict")
            ensure_live(row)
            return describe(row)
        return None

    with state.db.transaction() as conn:
        if (old := existing(conn)) is not None:
            return old
    sheets = parse(data, extension, state.settings.import_rows)
    stamp = datetime.now(UTC)
    identity = new_run_id()
    storage_key = f"staging/{identity}.{extension}"
    state.storage.publish(storage_key, "staging", data)
    record = {
        "id": identity, "idempotency_key": key, "upload_sha256": fingerprint, "format": extension,
        "status": "uploaded", "uploaded_by": actor.id, "storage_key": storage_key, "created_at": utc(stamp),
        "expires_at": utc(stamp + timedelta(hours=24)),
        "sheets_json": json_text([sheet.preview() for sheet in sheets]), "summary_json": None,
    }
    saved = False
    try:
        with state.db.transaction(write=True) as conn:
            if (old := existing(conn)) is not None:
                return old
            conn.execute(insert(job).values(**record))
            audit_event(conn, actor, actor.request_id, "upload", "import_job", identity, {})
        saved = True
    finally:
        if not saved:
            state.storage.path(storage_key, "staging").unlink(missing_ok=True)
    return describe(record)


def _timestamp(value, zone):
    if not value or not LOCAL_ISO.fullmatch(value):
        raise ValueError
    value = datetime.fromisoformat(value)
    if value.utcoffset() is not None:
        return utc(value)
    options = set()
    for fold in (0, 1):
        utc_value = value.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if utc_value.astimezone(zone).replace(tzinfo=None) == value:
            options.add(utc(utc_value))
    if len(options) != 1:
        raise ValueError
    return options.pop()


@dataclass
class ImportRow:
    number: int
    original: list[str | None]
    record: dict
    fingerprint: str


@dataclass
class ImportPlan:
    sheet: Sheet
    rows: list[ImportRow]
    errors: list[dict]


def prepare(state, row, mapping: ImportMapping):
    ensure_live(row)
    data = state.storage.read(row["storage_key"], "staging", row["upload_sha256"], state.settings.import_bytes)
    sheets = parse(data, row["format"], state.settings.import_rows)
    sheet = next((sheet for sheet in sheets if sheet.name == mapping.sheet), None)
    columns = mapping.columns.model_dump(exclude_none=True)
    if sheet is None or max(columns.values()) >= len(sheet.columns):
        raise APIError("invalid_mapping")
    try:
        zone = ZoneInfo(mapping.timezone)
    except (KeyError, ValueError):
        raise APIError("invalid_mapping") from None
    rows, errors = [], []
    for number, original in sheet.rows:
        values, problems = {}, []
        for field, index in columns.items():
            raw = original[index]
            try:
                if raw is None or not raw.strip():
                    if field in {"source_id", "defect_type"}:
                        values[field] = None
                    else:
                        problems.append((field, "required"))
                    continue
                value = raw.strip()
                if field == "inspected_at":
                    values[field] = _timestamp(value, zone)
                elif field in {"product_code", "process_code"}:
                    aliases = mapping.product_values if field == "product_code" else mapping.process_values
                    values[field] = aliases.get(external_id(value)) or code(value)
                elif field == "judgment":
                    values[field] = mapping.judgment_values[external_id(value)]
                elif field == "defect_type":
                    values[field] = mapping.defect_values[external_id(value)]
                else:
                    values[field] = external_id(value)
            except (ValueError, OverflowError, KeyError):
                problems.append((field, "invalid_timestamp" if field == "inspected_at" else "invalid_value"))
        if values.get("judgment") == "normal" and values.get("defect_type") is not None:
            problems.append(("defect_type", "normal_has_defect_type"))
        if (values.get("judgment") == "defective" and values.get("defect_type") is None
                and not (original[columns["defect_type"]] or "").strip()):
            problems.append(("defect_type", "explicit_mapping_required"))
        if problems:
            errors.extend({"row_number": number, "field": field, "code": reason} for field, reason in problems)
            continue
        fields = {key: value for key, value in values.items() if key != "source_id"}
        fingerprint = digest_json(fields)
        identity = values.get("source_id") or f"sha256:{fingerprint}"
        rows.append(ImportRow(number, original, {**fields, "source_id": identity}, fingerprint))
    if not sheet.rows:
        errors.append({"row_number": 1, "field": "sheet", "code": "no_data_rows"})
    return ImportPlan(sheet, rows, errors)


def resolve(conn, plan, mapping):
    catalog = {}
    for table, field in ((product, "product_code"), (process, "process_code")):
        codes = sorted({row.record[field] for row in plan.rows})
        found = {}
        for index in range(0, len(codes), 500):
            found.update(dict(conn.execute(select(table.c.code, table.c.id)
                                           .where(table.c.code.in_(codes[index:index + 500]))).tuples().all()))
        catalog[field] = found
    ids = sorted({row.record["source_id"] for row in plan.rows})
    existing = {}
    for index in range(0, len(ids), 500):
        query = select(inspection).where(inspection.c.source_kind == "spreadsheet",
                                         inspection.c.source_namespace == mapping.source_namespace,
                                         inspection.c.source_id.in_(ids[index:index + 500]))
        existing.update({row["source_id"]: row for row in conn.execute(query).mappings()})
    entries, errors = [], list(plan.errors)
    seen = {}
    for row in plan.rows:
        values = row.record
        product_id = catalog["product_code"].get(values["product_code"])
        process_id = catalog["process_code"].get(values["process_code"])
        if not product_id or not process_id:
            errors.append({"row_number": row.number, "field": "product_code" if not product_id else "process_code",
                           "code": "unknown_catalog_code"})
            continue
        record = {"product_id": product_id, "process_id": process_id, "inspected_at": values["inspected_at"],
                  "external_judgment": values["judgment"], "external_defect_type": values["defect_type"]}
        source_id = values["source_id"]
        old = existing.get(source_id)
        duplicate = None
        if old is not None:
            duplicate = old["id"] if all(old[key] == value for key, value in record.items()) else False
        elif source_id in seen:
            earlier = seen[source_id]
            duplicate = earlier.number if earlier.fingerprint == row.fingerprint else False
        if duplicate is False:
            errors.append({"row_number": row.number, "field": "source_id", "code": "source_conflict"})
            continue
        seen.setdefault(source_id, row)
        entries.append((row, record, duplicate))
    return entries, sorted(errors, key=lambda error: (error["row_number"], error["field"]))


def plan_id(row, mapping, entries):
    return digest_json({"version": 1, "upload": row["upload_sha256"], "mapping": mapping.model_dump(mode="json"),
                        "rows": [(item.number, item.record["source_id"], item.fingerprint, duplicate)
                                 for item, _, duplicate in entries]})


def preview_import(state, identity, mapping):
    with state.db.transaction() as conn:
        row = one(conn, job, job.c.id == identity)
    ensure_live(row)
    if row["status"] == "committed":
        raise APIError("plan_conflict")
    plan = prepare(state, row, mapping)
    with state.db.transaction(write=True) as conn:
        current = one(conn, job, job.c.id == identity)
        ensure_live(current)
        if current["status"] == "committed":
            raise APIError("plan_conflict")
        entries, errors = resolve(conn, plan, mapping)
        fingerprint = plan_id(row, mapping, entries) if not errors else None
        conn.execute(update(job).where(job.c.id == identity).values(
            status="previewed", source_namespace=mapping.source_namespace,
            mapping_json=mapping.model_dump_json(), plan_sha256=fingerprint))
    duplicate_count = sum(duplicate is not None for _, _, duplicate in entries)
    return {"plan_id": fingerprint, "row_count": len(plan.sheet.rows), "valid_count": len(entries) - duplicate_count,
            "duplicate_count": duplicate_count, "error_count": len({error["row_number"] for error in errors}),
            "sample_rows": [item.record for item in plan.rows[:SAMPLE_ROWS]], "errors": errors[:MAX_ERRORS]}


def commit_import(state, identity, payload, actor: Actor):
    def validate(row):
        ensure_live(row)
        if row["plan_sha256"] != payload.plan_id:
            raise APIError("plan_conflict")
        return json.loads(row["summary_json"]) if row["status"] == "committed" else None

    with state.db.transaction() as conn:
        row = one(conn, job, job.c.id == identity)
    if (result := validate(row)) is not None:
        return result
    mapping = ImportMapping.model_validate_json(row["mapping_json"])
    try:
        plan = prepare(state, row, mapping)
    except APIError as exc:
        if exc.code == "storage_unavailable":
            with state.db.transaction() as conn:
                if (result := validate(one(conn, job, job.c.id == identity))) is not None:
                    return result
        raise
    with state.db.transaction(write=True) as conn:
        current = one(conn, job, job.c.id == identity)
        if (result := validate(current)) is not None:
            return result
        entries, errors = resolve(conn, plan, mapping)
        if errors or plan_id(row, mapping, entries) != payload.plan_id:
            raise APIError("plan_conflict")
        stamp, inserted, counts = now(), {}, Counter()
        for item, fields, duplicate in entries:
            if duplicate is None:
                target = new_run_id()
                conn.execute(insert(inspection).values(
                    **fields, id=target, source_kind="spreadsheet", source_id=item.record["source_id"],
                    source_namespace=mapping.source_namespace, import_job_id=identity, created_at=stamp, created_by=actor.id,
                ))
                inserted[item.number] = target
                outcome = "imported"
            else:
                target = inserted[duplicate] if isinstance(duplicate, int) else duplicate
                outcome = "duplicate"
            counts[outcome] += 1
            conn.execute(insert(import_record).values(
                job_id=identity, row_number=item.number, normalized_sha256=item.fingerprint,
                inspection_id=target, outcome=outcome, original_json=json_text(item.original),
            ))
        result = {"job_id": identity, "imported_count": counts["imported"], "duplicate_count": counts["duplicate"],
                  "committed_at": stamp}
        conn.execute(update(job).where(job.c.id == identity).values(
            status="committed", committed_at=stamp, committed_by=actor.id, summary_json=json_text(result)))
        audit_event(conn, actor, actor.request_id, "commit", "import_job", identity, result)
    try:
        reap_imports(state)
    except (OSError, OperationalError):
        # The commit is durable. Maintenance can retry staging cleanup.
        logger.warning("Import staging cleanup deferred.")
    return result
