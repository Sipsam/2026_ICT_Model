"""Verify integrated authentication boundaries with temporary SQLite and synthetic inference."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import select

from ict_pipeline.app import accounts
from ict_pipeline.app.access import APPLICATION_PERMISSIONS, MODEL_PERMISSIONS, PREFIX, PUBLIC_AUTH
from ict_pipeline.app.db.models import audit, review, session, submission, user
from ict_pipeline.app.db.session import migration_config

from auth_fixtures import AUTH, PASSWORD, login
from test_application import app as app, catalogs, db as db, finished, settings as settings, submit
from test_visual_api import assert_error, upload, visual_fixture as visual_fixture

USERS = PREFIX + "/admin/users"
ORIGIN = "http://127.0.0.1"


def browser(app):
    return TestClient(app[0], base_url=ORIGIN, client=("127.0.0.1", 9000))


def register(client, username, *, extra=None):
    csrf = client.get(AUTH + "/csrf").json()["csrf_token"]
    return client.post(AUTH + "/register",
                       headers={"Origin": ORIGIN, "X-CSRF-Token": csrf},
                       json={"username": username, "display_name": username.title(), "password": PASSWORD,
                             **(extra or {})})


def enroll(admin, applicant, username, role):
    assert register(applicant, username).status_code == 201
    pending = admin.get(USERS, params={"status": "pending", "search": username}).json()["items"]
    identity = pending[0]["id"]
    assert admin.post(f"{USERS}/{identity}/approve", json={"role": role}).status_code == 200
    assert login(applicant, username).status_code == 200
    return identity


def test_every_integrated_api_has_an_explicit_policy(app):
    schema = app[0].openapi()
    actual = {(method.upper(), path) for path, methods in schema["paths"].items()
              if path.startswith((PREFIX + "/", "/v1/")) for method in methods}
    declared = {(method, PREFIX + path) for method, path in APPLICATION_PERMISSIONS.keys() | PUBLIC_AUTH}
    assert actual == declared | MODEL_PERMISSIONS.keys()


def test_registration_login_and_session_boundaries(app, db, monkeypatch):
    with browser(app) as admin:
        applicant = browser(app)
        for path in ("/dashboard", "/inspections", "/inspections/x/image", "/exports/inspections.csv",
                     "/system", "/admin/users"):
            assert_error(applicant.get(PREFIX + path), 401, "authentication_required")
        assert_error(applicant.get("/v1/models"), 401, "authentication_required")
        assert_error(applicant.post("/v1/predictions", headers={"Origin": ORIGIN}), 401, "authentication_required")
        assert applicant.get("/ready").json()["bundle_id"] is None
        data = {"username": "example-user", "display_name": "Example", "password": PASSWORD}
        endpoint = AUTH + "/register"
        assert_error(applicant.post(endpoint, json=data), 403, "local_access_required")
        assert_error(applicant.post(endpoint, json=data, headers={"Origin": ORIGIN}), 403, "csrf_required")
        assert_error(applicant.post(endpoint, json=data, headers={"Origin": ORIGIN, "X-CSRF-Token": "a" * 64}),
                     403, "csrf_required")
        assert_error(register(applicant, "example-user", extra={"role": "admin"}), 422, "invalid_request")
        created = register(applicant, "Example-User")
        assert created.json() == {"status": "pending"}
        assert_error(register(applicant, "example-user"), 409, "username_conflict")
        assert_error(login(applicant, "example-user"), 403, "account_pending")
        assert_error(login(applicant, "example-user", "incorrect"), 401, "invalid_credentials")
        assert_error(login(applicant, "unknown-user", "incorrect"), 401, "invalid_credentials")
        assert login(admin).status_code == 200
        account = admin.get(USERS, params={"search": "example-user"}).json()["items"][0]
        assert account["role"] is None and "password_hash" not in account
        assert admin.post(f"{USERS}/{account['id']}/approve", json={"role": "viewer"}).is_success
        signin = login(applicant, "example-user")
        assert "httponly" in signin.headers["set-cookie"].lower()
        assert "samesite=strict" in signin.headers["set-cookie"].lower()
        assert signin.headers["cache-control"] == "no-store"
        old = applicant.cookies.get("ict-session")
        assert old not in signin.text and PASSWORD not in signin.text
        with db.transaction() as conn:
            stored = conn.execute(select(session).where(session.c.user_id == account["id"])).mappings().one()
            assert stored["token_hash"] == hashlib.sha256(old.encode()).hexdigest()
            encoded = conn.scalar(select(user.c.password_hash).where(user.c.id == account["id"]))
            assert encoded.startswith("$argon2id$") and PASSWORD not in encoded
        assert login(applicant, "example-user").is_success
        assert applicant.cookies.get("ict-session") != old
        replay = browser(app)
        replay.cookies.set("ict-session", old)
        assert_error(replay.get(AUTH + "/me"), 401, "authentication_required")
        stamp = db.settings.session_idle_seconds
        with monkeypatch.context() as patch:
            actual_time = accounts.time
            patch.setattr(accounts, "time", lambda: actual_time() + stamp + 1)
            assert_error(applicant.get(AUTH + "/me"), 401, "authentication_required")
        logout = applicant.post(AUTH + "/logout")
        assert logout.status_code == 204 and not logout.content
        assert "content-type" not in logout.headers
        assert not applicant.cookies.get("ict-session")
        assert_error(applicant.get(AUTH + "/me"), 401, "authentication_required")
        assert register(applicant, "rejected-user").is_success
        denied = admin.get(USERS, params={"search": "rejected-user"}).json()["items"][0]["id"]
        assert admin.post(f"{USERS}/{denied}/reject").is_success
        assert_error(login(applicant, "rejected-user"), 403, "account_rejected")


def test_rate_limits_password_changes_and_reset(app):
    with browser(app) as admin:
        applicant = browser(app)
        other = browser(app)
        assert login(admin).is_success
        identity = enroll(admin, applicant, "password-user", "operator")
        assert login(other, "password-user").is_success
        changed = "different synthetic passphrase"
        payload = {"new_password": changed, "current_password": "incorrect"}
        assert_error(applicant.post(AUTH + "/change-password", json=payload), 403, "password_verification_failed")
        changed_response = applicant.post(AUTH + "/change-password", json={**payload, "current_password": PASSWORD})
        assert changed_response.status_code == 204 and not changed_response.content
        assert "content-type" not in changed_response.headers
        assert_error(other.get(AUTH + "/me"), 401, "authentication_required")
        assert_error(login(applicant, "password-user"), 401, "invalid_credentials")
        assert login(applicant, "password-user", changed).is_success
        target = f"{USERS}/{identity}/reset-password"
        assert admin.post(target, json={"temporary_password": PASSWORD}).is_success
        assert_error(applicant.get(AUTH + "/me"), 401, "authentication_required")
        assert login(applicant, "password-user").json()["password_reset_required"] is True
        assert_error(applicant.get(PREFIX + "/dashboard"), 403, "password_change_required")
        assert applicant.post(AUTH + "/change-password", json={**payload, "current_password": PASSWORD}).status_code == 204
        for _ in range(12):
            assert_error(login(other, "missing-account", "incorrect"), 401, "invalid_credentials")
        throttled = login(other, "missing-account", "incorrect")
        assert_error(throttled, 429, "auth_rate_limited")
        assert 1 <= int(throttled.headers["Retry-After"]) <= 300


def test_role_matrix_and_asynchronous_attribution(app, db):
    with browser(app) as admin:
        operator, reviewer, viewer = (browser(app) for _ in range(3))
        assert login(admin).is_success
        catalogs(admin)
        submitted_by = enroll(admin, operator, "test-operator", "operator")
        reviewed_by = enroll(admin, reviewer, "test-reviewer", "reviewer")
        viewer_id = enroll(admin, viewer, "test-viewer", "viewer")
        for client in (admin, reviewer, operator, viewer):
            assert client.get(PREFIX + "/dashboard").is_success
            assert client.get("/v1/models").is_success
        assert_error(upload(viewer), 403, "permission_denied")
        assert_error(submit(viewer), 403, "permission_denied")
        assert_error(operator.get(PREFIX + "/exports/inspections.csv"), 403, "permission_denied")
        assert_error(viewer.get(PREFIX + "/exports/inspections.xlsx"), 403, "permission_denied")
        assert_error(reviewer.post(PREFIX + "/imports"), 403, "permission_denied")
        assert_error(operator.post(f"{USERS}/{viewer_id}/approve", json={"role": "admin"}), 403, "permission_denied")
        assert_error(viewer.patch(f"{USERS}/{viewer_id}", json={"role": "admin"}), 403, "permission_denied")
        assert_error(operator.post(PREFIX + "/products", json={}), 403, "permission_denied")
        assert upload(operator).is_success
        # All requests share the app lifespan's event loop, as under Uvicorn.
        operator._transport.portal_factory = admin._portal_factory
        reviewer._transport.portal_factory = admin._portal_factory
        accepted = submit(operator)
        assert accepted.status_code == 202
        identity = accepted.json()["id"]
        assert operator.post(AUTH + "/logout").status_code == 204
        record = finished(reviewer, identity)["items"][0]["inspection_id"]
        path = f"{PREFIX}/inspections/{record}"
        before = reviewer.get(path).json()
        assert before["created_by"] == submitted_by
        assert viewer.get(path + "/image").is_success
        assert_error(browser(app).get(path + "/image"), 401, "authentication_required")
        review_body = {"expected_revision": 0, "final_judgment": "normal", "note": "synthetic verification"}
        assert_error(viewer.post(path + "/reviews", json=review_body), 403, "permission_denied")
        assert login(operator, "test-operator").is_success
        assert_error(operator.post(path + "/reviews", json=review_body), 403, "permission_denied")
        assert_error(reviewer.post(path + "/reviews", json={**review_body, "reviewer_id": "forged"}),
                     422, "invalid_request")
        result = reviewer.post(path + "/reviews", json=review_body)
        assert result.status_code == 201 and result.json()["reviewer_user_id"] == reviewed_by
        assert_error(reviewer.post(path + "/reviews", json=review_body), 409, "review_conflict")
        revision = reviewer.post(path + "/reviews", json={**review_body, "expected_revision": 1}).json()
        assert revision["previous_revision"] == 1
        after = reviewer.get(path).json()
        assert before["ai_evidence"] == after["ai_evidence"]
        log = admin.get(PREFIX + "/admin/audit-logs", params={"actor": reviewed_by}).json()["items"]
        assert {event["action"] for event in log} >= {"review", "review_revision"}
        assert all(event["actor_role"] == "reviewer" for event in log)
        with db.transaction() as conn:
            assert conn.scalar(select(submission.c.submitted_by).where(submission.c.id == identity)) == submitted_by
            assert conn.scalar(select(review.c.reviewer_user_id).where(review.c.revision == 1)) == reviewed_by
        assert admin.patch(f"{USERS}/{submitted_by}", json={"role": "viewer"}).is_success
        assert_error(operator.get(AUTH + "/me"), 401, "authentication_required")
        assert login(operator, "test-operator").json()["role"] == "viewer"
        assert_error(upload(operator), 403, "permission_denied")
        assert admin.post(f"{USERS}/{submitted_by}/disable").is_success
        assert_error(operator.get(AUTH + "/me"), 401, "authentication_required")
        assert_error(login(operator, "test-operator"), 403, "account_disabled")
        assert admin.post(f"{USERS}/{submitted_by}/enable").is_success
        assert login(operator, "test-operator").is_success
        assert admin.post(f"{USERS}/{submitted_by}/revoke-sessions").is_success
        assert_error(operator.get(AUTH + "/me"), 401, "authentication_required")


def test_last_active_admin_guard_serializes_changes(app):
    with browser(app) as first:
        second = browser(app)
        a = login(first).json()["id"]
        b = enroll(first, second, "another-admin", "admin")
        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(client.patch, f"{USERS}/{identity}", json={"role": "viewer"})
                        for client, identity in ((first, a), (second, b))]
            assert sorted(result.result().status_code for result in requests) == [200, 409]
        remaining, identity = (first, a) if first.get(AUTH + "/me").is_success else (second, b)
        assert_error(remaining.post(f"{USERS}/{identity}/disable"), 409, "last_administrator")


def test_upgrade_preserves_legacy_audit(settings):
    from ict_pipeline.app.db.session import Database

    settings.ensure_layout()
    db = Database(settings)
    try:
        config = migration_config()
        with db.transaction(write=True) as conn:
            config.attributes["connection"] = conn
            command.upgrade(config, "0001_inspection")
            conn.exec_driver_sql("INSERT INTO audit_event VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                 ("old-id", "shared label", "review", "inspection", "target",
                                  "2026-06-01T00:00:00Z", "request", '{"revision":1}'))
            old = conn.exec_driver_sql("SELECT * FROM audit_event").one()
        assert db.upgrade() == "0002_authentication"
        with db.transaction() as conn:
            upgraded = conn.execute(select(audit)).one()
            assert upgraded[:len(old)] == old
            assert upgraded[len(old):] == (None, None, None)
            assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    finally:
        db.engine.dispose()
