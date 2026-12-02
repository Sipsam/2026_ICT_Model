"""Synthetic account fixtures for tests that use the real integrated service."""

from ict_pipeline.app.accounts import Registration, create_account
from ict_pipeline.workspace import new_run_id

ADMIN = "fixture-admin"
PASSWORD = "synthetic fixture passphrase"
AUTH = "/api/v1/auth"


def seed_admin(db):
    return create_account(db, Registration(username=ADMIN, display_name="Fixture Administrator", password=PASSWORD),
                          new_run_id(), bootstrap=True)


def login(client, username=ADMIN, password=PASSWORD, *, origin=None, request_headers=None, persist=True):
    if request_headers:
        client.headers.update(request_headers)
    csrf = client.get(AUTH + "/csrf").json()["csrf_token"]
    headers = {"Origin": origin or str(client.base_url).rstrip("/"), "X-CSRF-Token": csrf}
    response = client.post(AUTH + "/login", headers=headers, json={"username": username, "password": password})
    if persist and response.is_success:
        client.headers.update({**headers, "X-CSRF-Token": client.get(AUTH + "/csrf").json()["csrf_token"]})
    return response
