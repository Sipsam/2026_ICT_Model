"""Local API and SQLite acceptance tests with synthetic inspection evidence."""

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import pytest

pytest.importorskip("fastapi", minversion="0.139")
pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")
pytest.importorskip("openpyxl")
pytest.importorskip("defusedxml")

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from ict_pipeline.app.db.models import audit, image, inference, inspection, job, metadata, review, submission
from ict_pipeline.app.db.session import Database, DatabaseError, root_lock
from ict_pipeline.app.schemas import now
from ict_pipeline.app.settings import AppSettings
from ict_pipeline.workspace import new_run_id

from auth_fixtures import login, seed_admin
from test_visual_api import PIN, assert_error, jpeg_or_png, upload
from test_visual_api import visual_fixture as visual_fixture

APP = "/api/v1"
DAYS = {"from": "2026-06-01T00:00:00+09:00", "to": "2026-06-03T00:00:00+09:00"}
DATE = "2026-06-01T20:00:00Z"
CODE = "PCB"
PROCESS = "SMT"


@pytest.fixture
def settings(tmp_path):
    return AppSettings(root=tmp_path / "application", page_size=2, import_rows=10, export_rows=2)


@pytest.fixture
def db(settings):
    settings.ensure_layout()
    db = Database(settings)
    assert db.upgrade() == "0002_authentication"
    seed_admin(db)
    db.engine.dispose()
    yield db
    db.engine.dispose()


@pytest.fixture
def app(db, settings, visual_fixture):
    return visual_fixture(settings)


@pytest.fixture
def client(app):
    with TestClient(app[0], base_url="http://127.0.0.1", client=("127.0.0.1", 51900)) as client:
        assert login(client).status_code == 200
        yield client


def request(client, method, route, expected=200, **kwargs):
    response = client.request(method, APP + route, **kwargs)
    assert response.status_code == expected, response.text
    return response.json()


def catalogs(client):
    for route, code, name in (("products", CODE, "기판"), ("processes", PROCESS, "솔더 검사")):
        request(client, "POST", f"/{route}", 201, json={"code": code.lower(), "name": name})


def submit(client, *, items=None, images=None, key="image-key"):
    if items is None:
        items = [{"product_code": CODE, "process_code": PROCESS, "inspected_at": DATE}]
    if images is None:
        images = [jpeg_or_png()]
    return client.post(APP + "/inspection-submissions",
                       files=[("images", ("../incoming.png", value, "image/png")) for value in images],
                       data={"details": json.dumps({"items": items})}, headers={"Idempotency-Key": key})


def finished(client, submission):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        value = request(client, "GET", f"/inspection-submissions/{submission}")
        if value["state"] != "running":
            return value
        sleep(0.02)
    raise AssertionError("Submission still running")


def test_migration_and_exclusive_root(settings):
    settings.ensure_layout()
    db = Database(settings)
    try:
        assert db.revisions() == (None, "0002_authentication")
        assert not settings.database.exists()
        with pytest.raises(DatabaseError, match="revision"):
            db.ready()
        with root_lock(settings), pytest.raises(DatabaseError, match="already in use"):
            with root_lock(settings):
                pass
        assert db.upgrade() == db.upgrade() == db.ready()
        with db.transaction() as conn:
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar_one() == "wal"
            assert conn.exec_driver_sql("PRAGMA integrity_check").scalar_one() == "ok"
            assert compare_metadata(MigrationContext.configure(conn), metadata) == []
        with pytest.raises(IntegrityError), db.transaction(write=True) as conn:
            conn.execute(insert(review).values(inspection_id=new_run_id(), revision=1, reviewer_id="local",
                                                final_judgment="normal", note="", reviewed_at=now()))
        with pytest.raises(IntegrityError), db.transaction(write=True) as conn:
            conn.execute(insert(submission).values(
                id=new_run_id(), idempotency_key="bad", request_sha256=PIN, state="completed", item_count=1,
                completed_count=0, created_at=now(), updated_at=now(), result_json="[]"))
    finally:
        db.engine.dispose()


def test_migration_rejects_unversioned_database(settings):
    settings.ensure_layout()
    db = Database(settings)
    try:
        with db.transaction(write=True) as conn:
            conn.exec_driver_sql("CREATE TABLE legacy (value TEXT)")
            conn.exec_driver_sql("INSERT INTO legacy VALUES ('keep')")
        with pytest.raises(DatabaseError, match="unversioned"):
            db.upgrade()
        with db.transaction() as conn:
            assert conn.exec_driver_sql("SELECT value FROM legacy").scalar_one() == "keep"
    finally:
        db.engine.dispose()


def test_catalog_and_access(client):
    catalogs(client)
    assert_error(client.get(APP + "/system", headers={"Origin": "http://localhost"}), 403, "local_access_required")
    assert_error(client.get(APP + "/system", headers={"Host": "external.invalid"}), 403, "local_access_required")
    assert request(client, "GET", "/system")["model"]["bundle_id"] == PIN
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/predictions/batch" in paths
    assert paths[APP + "/inspection-submissions"]["post"]["requestBody"]["content"]["multipart/form-data"]
    assert_error(client.post(APP + "/products", json={"code": "pCb", "name": "duplicate"}), 409, "code_conflict")
    assert_error(client.post(APP + "/products", json={"code": "x" * (129 * 1024)}), 413, "request_too_large")
    assert_error(client.post(APP + "/products", json={"code": "bad code", "name": "Invalid"}), 422, "invalid_request")
    for route in ("/products", "/processes"):
        entry = request(client, "GET", route)["items"][0]
        path = f"{route}/{entry['id']}"
        assert request(client, "GET", path) == entry
        assert request(client, "PATCH", path, json={"active": False, "name": "변경"})["name"] == "변경"
        assert request(client, "GET", route, params={"active": True})["items"] == []
    assert_error(submit(client), 422, "invalid_catalog")


def test_inspection_review_restart_and_shared_admission(client, app, db, monkeypatch):
    catalogs(client)
    service, initialized, started, release = app
    normal_inspect = service.state.active[1].inspect

    def block(_self, data, request_id, **kwargs):
        if kwargs.get("domain") == "block":
            started.set()
            assert release.wait(5)
        return normal_inspect(data, request_id, **kwargs)

    monkeypatch.setattr(type(service.state.active[1]), "inspect", block)
    with ThreadPoolExecutor(max_workers=1) as pool:
        model_request = pool.submit(upload, client, request_id="blocked")
        try:
            assert started.wait(5)
            assert_error(submit(client), 429, "busy")
        finally:
            release.set()
        assert model_request.result(timeout=5).status_code == 200
    started.clear()
    release.clear()
    entries = [{"product_code": CODE, "process_code": PROCESS, "inspected_at": DATE, "domain": "block"}] * 2
    try:
        response = submit(client, items=entries, images=[jpeg_or_png(), b"bad"])
        assert response.status_code == 202, response.text
        location = response.headers["Location"]
        assert started.wait(5)
        assert_error(upload(client), 429, "busy")
        assert client.get(location).json()["state"] == "running"
        assert request(client, "GET", "/dashboard", params=DAYS)["summary"]["total"] == 0
    finally:
        release.set()
    result = finished(client, response.json()["id"])
    assert result["completed_count"] == 2
    assert result["items"][1]["error"]["code"] == "unsupported_image_format"
    assert submit(client, items=entries, images=[jpeg_or_png(), b"bad"]).json()["id"] == result["id"]
    assert_error(submit(client, items=entries, images=[jpeg_or_png(), b"different"]), 409, "idempotency_conflict")
    identity = result["items"][0]["inspection_id"]
    route = f"/inspections/{identity}"
    original = request(client, "GET", route)
    assert original["ai_defect_types"] == ["short"] and original["execution_status"] == "incomplete"
    assert original["ai_evidence"]["objects"][0]["roi"]["crop_bounds"] == [0, 0, 4, 4]
    assert original["image"]["original_filename"] == "incoming.png"
    image_response = client.get(original["image"]["url"])
    assert image_response.content == jpeg_or_png()
    assert image_response.headers["X-Content-Type-Options"] == "nosniff"

    with pytest.raises(IntegrityError), db.transaction(write=True) as conn:
        conn.execute(update(inference).where(inference.c.inspection_id == identity).values(ai_judgment="normal"))
    with pytest.raises(IntegrityError), db.transaction(write=True) as conn:
        conn.execute(update(image).where(image.c.inspection_id == identity).values(storage_key="../any.png"))
    body = {"expected_revision": 0, "final_judgment": "normal", "note": "검토 완료"}
    assert request(client, "POST", route + "/reviews", 201, json=body)["revision"] == 1
    assert_error(client.post(APP + route + "/reviews", json=body), 409, "review_conflict")
    body = {**body, "expected_revision": 1, "final_judgment": "defective", "final_defect_type": "short", "note": ""}
    assert request(client, "POST", route + "/reviews", 201, json=body)["revision"] == 2
    revisions = request(client, "GET", route + "/reviews", params={"limit": 1})
    assert revisions["items"][0]["revision"] == 2
    assert request(client, "GET", route + "/reviews",
                   params={"cursor": revisions["next_cursor"]})["items"][0]["revision"] == 1
    assert request(client, "GET", route)["ai_evidence"] == original["ai_evidence"]
    assert request(client, "GET", "/dashboard", params=DAYS)["summary"]["ai_human_agreement"]["rate"] is None
    assert initialized == [True]
    with db.transaction() as conn:
        assert len(conn.execute(select(audit).where(audit.c.action.in_(("review", "review_revision")))).all()) == 2
        assert len(conn.execute(select(inspection)).all()) == 1


def test_hard_failure_and_startup_recovery(app, db, monkeypatch):
    service = app[0]
    with TestClient(service, base_url="http://127.0.0.1", client=("127.0.0.1", 1)) as client:
        assert login(client).status_code == 200
        catalogs(client)
        real = service.state.active[1].inspect

        def fail(_self, data, request_id, **kwargs):
            record = real(data, "failed", **kwargs).record
            record["request_id"] = request_id
            return type("Result", (), {"record": record})()

        monkeypatch.setattr(type(service.state.active[1]), "inspect", fail)
        accepted = submit(client)
        assert accepted.status_code == 202, accepted.text
        completed = finished(client, accepted.json()["id"])
        item = completed["items"][0]
        assert item["error"]["code"] == "prediction_failed"
        identity = item["inspection_id"]
        detail = request(client, "GET", f"/inspections/{identity}")
        assert detail["ai_judgment"] is None and detail["display_judgment"] == "inference_failed"
        assert detail["inference_error"]["code"] == "prediction_failed" and detail["image_available"]
    interrupted = new_run_id()
    with db.transaction(write=True) as conn:
        conn.execute(insert(submission).values(
            id=interrupted, idempotency_key="old", request_sha256=PIN, state="running", item_count=1,
            completed_count=0, created_at=now(), updated_at=now(), result_json="[]"))
    with TestClient(service, base_url="http://127.0.0.1", client=("127.0.0.1", 1)) as client:
        assert login(client).status_code == 200
        assert request(client, "GET", f"/inspection-submissions/{interrupted}")["state"] == "interrupted"
        assert request(client, "GET", f"/inspections/{identity}") == detail


MAPPING = {"sheet": "CSV", "columns": {"product_code": 0, "process_code": 1, "judgment": 2, "defect_type": 3,
                                     "inspected_at": 4, "source_id": 5},
           "source_namespace": "fixture", "timezone": "Asia/Seoul",
           "judgment_values": {"합격": "normal", "검출": "defective"},
           "defect_values": {"쇼트": "short", "미분류": None}, "product_values": {"기판": CODE}}
HEADER = ["품목", "공정", "판정", "유형", "시간", "원천 ID"]
ROWS = [["기판", PROCESS, "검출", "쇼트", "2026-06-02T05:00:00", "=SUM(1,2)"],
        ["기판", PROCESS, "합격", None, "2026-06-01T05:00:00", "other"]]


def table_bytes(rows, xlsx=False):
    if xlsx:
        book = Workbook()
        sheet = book.active
        sheet.title = "Results"
        sheet.append(HEADER)
        for row in rows:
            sheet.append(row)
        stream = io.BytesIO()
        book.save(stream)
        book.close()
        return stream.getvalue()
    text = io.StringIO()
    csv.writer(text).writerows([HEADER, *rows])
    return text.getvalue().encode("utf-8-sig")


def upload_table(client, data, kind="csv", key="first"):
    return client.post(APP + "/imports", files={"file": (f"results.{kind}", data)},
                       headers={"Idempotency-Key": key})


def import_csv(client, rows=ROWS, key="first", mapping=MAPPING):
    uploaded = upload_table(client, table_bytes(rows), key=key)
    assert uploaded.status_code == 201, uploaded.text
    route = f"/imports/{uploaded.json()['id']}"
    preview = request(client, "POST", route + "/preview", json=mapping)
    return route, preview


def confirm(client, route, plan, expected=200):
    return request(client, "POST", route + "/commit", expected,
                   json={"plan_id": plan, "duplicate_policy": "skip_identical"})


def test_csv_mapping_duplicates_history_dashboard_export(client):
    catalogs(client)
    route, preview = import_csv(client, [*ROWS, ROWS[0]])
    assert (preview["row_count"], preview["valid_count"], preview["duplicate_count"]) == (3, 2, 1)
    assert request(client, "GET", "/inspections", params=DAYS)["items"] == []
    saved = confirm(client, route, preview["plan_id"])
    assert (saved["imported_count"], saved["duplicate_count"]) == (2, 1)
    assert confirm(client, route, preview["plan_id"]) == saved
    again, preview = import_csv(client, key="second")
    assert preview["duplicate_count"] == 2
    assert confirm(client, again, preview["plan_id"])["imported_count"] == 0
    assert_error(upload_table(client, table_bytes([ROWS[1]])), 409, "idempotency_conflict")

    page = request(client, "GET", "/inspections", params={**DAYS, "limit": 1})
    item = page["items"][0]
    detail = request(client, "GET", f"/inspections/{item['id']}")
    assert detail["source_id"] == "=SUM(1,2)" and detail["ai_evidence"] is None
    assert detail["import_origin"]["original_values"] == ROWS[0]
    assert item["display_judgment"] == "defective" and item["ai_judgment"] is None
    assert request(client, "GET", "/inspections", params={
        **DAYS, "cursor": page["next_cursor"]})["items"][0]["display_judgment"] == "normal"
    assert_error(client.get(APP + "/inspections", params={**DAYS, "judgment": "normal", "cursor": page["next_cursor"]}),
                 422, "invalid_cursor")
    assert len(request(client, "GET", "/inspections", params={**DAYS, "defect_type": "short"})["items"]) == 1
    assert not request(client, "GET", "/inspections", params={**DAYS, "ai_judgment": "defective"})["items"]
    assert not request(client, "GET", "/inspections", params={**DAYS, "to": "2026-06-01T05:00:00+09:00"})["items"]

    dashboard = request(client, "GET", "/dashboard", params=DAYS)
    assert dashboard["summary"]["total"] == 2 and dashboard["summary"]["defective"] == 1
    assert dashboard["summary"]["ai_human_agreement"] == {"numerator": 0, "denominator": 0, "sample_count": 0,
                                                          "rate": None}
    assert [day["total"] for day in dashboard["trend"]] == [1, 1]
    assert dashboard["top_defects"][0]["code"] == "short"
    analytics = request(client, "GET", "/analytics", params=DAYS)
    assert analytics["by_product"][0]["total"] == 2 and analytics["by_process"][0]["total"] == 2
    assert analytics["recurrence"][0]["last_occurrence"] == "2026-06-02"
    for kind in ("csv", "xlsx"):
        response = client.get(APP + f"/exports/inspections.{kind}", params={**DAYS, "judgment": "defective"})
        assert response.status_code == 200, response.text
        if kind == "csv":
            assert response.content.startswith(b"\xef\xbb\xbf")
            rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
            assert len(rows) == 1 and rows[0]["source_id"] == "'=SUM(1,2)"
            assert rows[0]["external_defect_type"] == "short" and rows[0]["ai_judgment"] == ""
        else:
            book = load_workbook(io.BytesIO(response.content), read_only=True)
            try:
                header, values = list(book.active.rows)
                source = values[[cell.value for cell in header].index("source_id")]
                assert source.value == "=SUM(1,2)" and source.data_type == "s"
            finally:
                book.close()


def test_xlsx_security_validation_and_atomic_recheck(client, db):
    catalogs(client)
    assert_error(upload_table(client, b"\xff", key="encoding"), 422, "invalid_spreadsheet")
    assert_error(upload_table(client, b"invalid", "xlsx", "malformed"), 422, "invalid_spreadsheet")
    assert_error(upload_table(client, b"invalid", "xlsm", "old"), 415, "unsupported_spreadsheet")
    assert_error(upload_table(client, table_bytes([ROWS[0]], True), "xlsx", "formula"), 422, "spreadsheet_formula")
    assert_error(upload_table(client, table_bytes(ROWS * 6), key="rows"), 413, "spreadsheet_limit")
    assert_error(upload_table(client, table_bytes([["가" * 1400]]), key="cell"), 413, "spreadsheet_limit")
    assert_error(upload_table(client, b"x" * (10 * 1024**2), key="bytes"), 413, "request_too_large")
    uploaded = upload_table(client, table_bytes([ROWS[1]], True), "xlsx")
    assert uploaded.status_code == 201, uploaded.text
    identity = uploaded.json()["id"]
    route = f"/imports/{identity}"
    mapping = {**MAPPING, "sheet": "Results"}
    pending = request(client, "POST", route + "/preview", json=mapping)
    assert pending["valid_count"] == 1
    competing, plan = import_csv(client, [ROWS[1]], key="competing")
    confirm(client, competing, plan["plan_id"])
    stale = client.post(APP + route + "/commit", json={"plan_id": pending["plan_id"],
                                                       "duplicate_policy": "skip_identical"})
    assert_error(stale, 409, "plan_conflict")
    assert request(client, "GET", route)["status"] == "previewed"
    refreshed = request(client, "POST", route + "/preview", json=mapping)
    assert confirm(client, route, refreshed["plan_id"])["duplicate_count"] == 1
    with db.transaction() as conn:
        assert conn.execute(select(job.c.storage_key).where(job.c.id == identity)).scalar_one() is None
        assert len(conn.execute(select(inspection)).all()) == 1

    invalid = [*ROWS[1]]
    invalid[4] = "2026-11-01T01:30:00"
    _, errors = import_csv(client, [invalid], key="ambiguous", mapping={**MAPPING, "timezone": "America/New_York"})
    assert errors["plan_id"] is None and errors["errors"][0]["code"] == "invalid_timestamp"
    conflict = [*ROWS[1]]
    conflict[4] = "2026-06-02T05:00:00"
    _, errors = import_csv(client, [conflict], key="conflict")
    assert errors["plan_id"] is None and errors["errors"][0]["code"] == "source_conflict"


def test_import_rollback_and_xlsx_success(client, db):
    catalogs(client)
    safe_rows = [[*ROWS[0][:-1], "other-defect"], ROWS[1]]
    response = upload_table(client, table_bytes(safe_rows, True), "xlsx")
    assert response.status_code == 201, response.text
    route = f"/imports/{response.json()['id']}"
    mapping = {**MAPPING, "sheet": "Results", "columns": {
        key: value for key, value in MAPPING["columns"].items() if key != "source_id"
    }}
    preview = request(client, "POST", route + "/preview", json=mapping)
    assert preview["valid_count"] == 2
    with db.transaction(write=True) as conn:
        conn.exec_driver_sql("""CREATE TRIGGER fixture_abort BEFORE INSERT ON import_record
            WHEN NEW.row_number = 3 BEGIN SELECT RAISE(ABORT, 'fixture rollback'); END""")
    assert confirm(client, route, preview["plan_id"], expected=500)["error"]["code"] == "internal_error"
    assert request(client, "GET", route)["status"] == "previewed"
    assert request(client, "GET", "/inspections", params=DAYS)["items"] == []
    with db.transaction(write=True) as conn:
        conn.exec_driver_sql("DROP TRIGGER fixture_abort")
    assert confirm(client, route, preview["plan_id"])["imported_count"] == 2
    duplicate_route, duplicate = import_csv(client, safe_rows, key="csv-copy", mapping={**mapping, "sheet": "CSV"})
    assert duplicate["duplicate_count"] == 2
    assert confirm(client, duplicate_route, duplicate["plan_id"])["imported_count"] == 0


def test_import_expiration_storage_paths_and_export_limit(client, db, settings):
    from ict_pipeline.app.storage import Storage

    store = Storage(settings.root)
    for key in ("images/../db/inspection.sqlite3", "images/C:/source.png", "images/../" + PIN + ".png"):
        with pytest.raises(ValueError):
            store.path(key, "images")
    route, _ = import_csv(client, [])
    identity = route.rsplit("/", 1)[-1]
    with db.transaction(write=True) as conn:
        conn.execute(update(job).where(job.c.id == identity).values(expires_at="2000-01-01T00:00:00.000000Z"))
    assert_error(client.get(APP + route), 410, "import_expired")
    catalogs(client)
    extra = [*ROWS[1][:-1], "extra"]
    route, plan = import_csv(client, [*ROWS, extra], key="export-limit")
    confirm(client, route, plan["plan_id"])
    assert_error(client.get(APP + "/exports/inspections.csv", params=DAYS), 413, "export_limit")
    assert request(client, "GET", "/inspections", params=DAYS)["next_cursor"]
    assert_error(client.get(APP + "/inspections", params={"from": "12345"}), 422, "invalid_request")


def test_model_failure_keeps_database_workflows(settings, db, monkeypatch, tmp_path):
    from ict_pipeline.api import visual_app
    from ict_pipeline.config.settings import ResourceSettings
    from ict_pipeline.workspace import Workspace

    def unexpected_load(*args):
        pytest.fail("A missing installed bundle must not attempt to initialize predictors.")

    monkeypatch.setattr(visual_app, "load_bundle", unexpected_load)
    app = visual_app.create_visual_app(Workspace(tmp_path / "model"), None, ResourceSettings(),
                                       app_settings=settings)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1)) as client:
        assert login(client).status_code == 200
        assert client.get("/ready").status_code == 503
        assert request(client, "GET", "/system")["database"]["status"] == "ready"
        assert request(client, "GET", "/system")["model"]["error"] == "bundle_not_ready"
        catalogs(client)
        assert_error(submit(client), 503, "bundle_not_ready")
        route, preview = import_csv(client)
        assert confirm(client, route, preview["plan_id"])["imported_count"] == 2


def test_spreadsheet_zip_member_bounds_and_external_links(client):
    from zipfile import ZipFile

    def zip_with(name, data):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as workbook:
            workbook.writestr(name, data)
        return stream.getvalue()

    assert_error(upload_table(client, zip_with("../book.xml", b"<sheet/>"), "xlsx", "path"),
                 422, "invalid_spreadsheet")
    assert_error(upload_table(client, zip_with("xl/worksheets/sheet.xml",
                      b'<worksheet><sheetData><row r="900000"/></sheetData></worksheet>'), "xlsx", "row"),
                 413, "spreadsheet_limit")
    assert_error(upload_table(client, zip_with("xl/_rels/book.xml.rels",
                      b'<Relationships><Relationship TargetMode="External"/></Relationships>'), "xlsx", "external"),
                 415, "unsupported_spreadsheet")
    assert_error(upload_table(client, zip_with("book.xml", b'<!DOCTYPE a [<!ENTITY x "value">]><a>&x;</a>'),
                              "xlsx", "entity"),
                 422, "invalid_spreadsheet")
