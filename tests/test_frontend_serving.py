"""Exercise the Vite build contract through the existing FastAPI factory."""

import json
import os

import pytest

pytest.importorskip("fastapi", minversion="0.139")
pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")
pytest.importorskip("openpyxl")
pytest.importorskip("defusedxml")

from auth_fixtures import login, seed_admin
from test_visual_api import PIN, assert_error, upload
from test_visual_api import visual_fixture as visual_fixture

from ict_pipeline.app.db.session import Database
from ict_pipeline.app.frontend import FrontendBuildError
from ict_pipeline.app.settings import AppSettings

from fastapi.testclient import TestClient

JS = "assets/index-Abcd1234.js"
CSS = "assets/index-Efgh5678.css"
ROUTES = (
    "/", "/inspection-management", "/data-import", "/results",
    "/results/4442d392-1338-4310-a77b-12db36423b8e",
    "/login", "/register", "/pending-approval", "/403", "/profile", "/admin/users", "/admin/audit-logs",
    "/defect-types", "/data-management", "/model-management", "/analytics", "/settings",
)


@pytest.fixture
def build(tmp_path):
    root = tmp_path / "dist"
    for path, contents in {
        "index.html": f'<!doctype html><script type="module" src="/{JS}"></script>'
                      f'<link rel="stylesheet" href="/{CSS}"><div id="root"></div>',
        ".vite/manifest.json": json.dumps({"index.html": {"isEntry": True, "file": JS, "css": [CSS]}}),
        JS: "export {};",
        CSS: "body {}",
    }.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(contents, encoding="utf-8")
    return root


@pytest.fixture
def app_settings(tmp_path):
    settings = AppSettings(root=tmp_path / "app")
    settings.ensure_layout()
    db = Database(settings)
    try:
        db.upgrade()
        seed_admin(db)
    finally:
        db.engine.dispose()
    return settings


def test_static_routes_assets_and_api(visual_fixture, app_settings, build):
    model_only, _, _, _ = visual_fixture()
    app_only, _, _, _ = visual_fixture(app_settings)
    app, initialized, _, _ = visual_fixture(app_settings, build)
    assert app.openapi() == app_only.openapi()
    for api in (model_only, app_only):
        with TestClient(api, base_url="http://127.0.0.1", client=("127.0.0.1", 1234)) as client:
            if api is app_only:
                assert_error(client.get("/v1/models"), 401, "authentication_required")
                assert login(client).status_code == 200
            assert client.get("/v1/models").json()["bundle_id"] == PIN
            assert client.get("/api/v1/system").status_code == (200 if api is app_only else 404)
            assert_error(client.get("/"), 404, "not_found")
            if api is app_only:
                assert client.post("/api/v1/products", json={"code": "PCB", "name": "Board"}).status_code == 201

    del initialized[:]
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234)) as client:
        assert login(client).status_code == 200
        for path in ROUTES:
            page = client.get(path)
            assert page.status_code == 200
            assert page.headers["cache-control"] == "no-cache"
            assert page.content == (build / "index.html").read_bytes()
            head = client.head(path)
            assert head.status_code == 200 and head.content == b""
            assert head.headers["content-length"] == page.headers["content-length"]
        for path, mime in ((JS, "text/javascript"), (CSS, "text/css")):
            asset = client.get(f"/{path}")
            assert asset.status_code == 200 and asset.headers["content-type"].startswith(mime)
            assert asset.headers["x-content-type-options"] == "nosniff"
            for response in (asset, client.head(f"/{path}"),
                             client.get(f"/{path}", headers={"If-None-Match": asset.headers["etag"]})):
                assert response.headers["cache-control"] == "public, max-age=31536000, immutable"
            assert client.get(f"/{path}", headers={"If-None-Match": asset.headers["etag"]}).status_code == 304
        for path in ("/health", "/ready", "/v1/models", "/api/v1/system", "/openapi.json", "/docs", "/redoc"):
            response = client.get(path)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert upload(client).status_code == 200

        (build / "assets/extra-12345678.js").write_text("unlisted", encoding="utf-8")
        for path in (
            "/api", "/api/v1", "/api/v1/unknown", "/v1/unknown", "/assets/missing.css", "/unknown-ui",
            "/results/missing.png", "/assets/extra-12345678.js", "/.vite/manifest.json", "/.env.local",
            "/assets/%2e%2e/index.html", f"/assets/sneaky/%2e%2e/{JS.split('/')[1]}",
            "/assets/%2e%2e%5cindex.html", "/assets/C:%5cWindows%5cwin.ini", f"/assets/%2f{JS.split('/')[1]}",
            "/db/inspection.sqlite3", "/images/original.jpg",
        ):
            response = client.get(path)
            assert_error(response, 404, "not_found")
            assert response.headers["cache-control"] == "no-store"
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            assert_error(client.request(method, "/results"), 405, "method_not_allowed")
        for path in ("/", f"/{JS}", "/api/v1/system"):
            for headers in ({"Host": "untrusted.invalid"}, {"Origin": "https://untrusted.invalid"}):
                response = client.get(path, headers=headers)
                assert_error(response, 403, "local_access_required")
                assert response.headers["cache-control"] == "no-store"
        del client.headers["Origin"]
        assert_error(client.post("/api/v1/products", json={}), 403, "local_access_required")
        assert_error(client.post("/api/v1/products", json={}, headers={"Origin": "null"}), 403, "local_access_required")
        assert client.post("/api/v1/products", json={"code": "SMT", "name": "Surface mount"},
                           headers={"Origin": "http://127.0.0.1"}).status_code == 201
    assert initialized == [True]


@pytest.mark.parametrize(("file", "replacement", "error"), [
    ("index.html", None, "index.html"),
    (".vite/manifest.json", None, "Vite manifest"),
    (JS, None, "asset"),
    (".vite/manifest.json", "[]", "manifest"),
    (".vite/manifest.json", "{bad", "manifest"),
    (".vite/manifest.json", '{"index.html":{"file":"assets/../private-Abcd1234.js"}}', "Unsafe"),
    (".vite/manifest.json", '{"index.html":{"file":"C:/private-Abcd1234.js"}}', "Unsafe"),
    ("index.html", '<script type="module" src="https://other.invalid/ui.js"></script>', "Unexpected"),
])
def test_invalid_build_fails_before_loading(visual_fixture, app_settings, build, file, replacement, error):
    _, initialized, _, _ = visual_fixture()
    if replacement is None:
        (build / file).unlink()
    else:
        (build / file).write_text(replacement, encoding="utf-8")
    with pytest.raises(FrontendBuildError, match=error):
        visual_fixture(app_settings, build)
    assert initialized == []


def test_build_root_and_link_checks(visual_fixture, app_settings, build, tmp_path):
    for root, error in (
        (tmp_path / "missing", "root is missing"),
        (build / "index.html", "must be a directory"),
        (build.relative_to(tmp_path), "absolute"),
        (app_settings.root, "separate"),
    ):
        with pytest.raises(FrontendBuildError, match=error):
            visual_fixture(app_settings, root)
    with pytest.raises(ValueError, match="requires an application root"):
        visual_fixture(None, build)
    app, _, _, _ = visual_fixture(app_settings, build)
    private = tmp_path / "private.js"
    private.write_text("private", encoding="utf-8")
    asset = build / JS
    asset.unlink()
    os.link(private, asset)
    with pytest.raises(FrontendBuildError, match="unlinked"):
        visual_fixture(app_settings, build)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234)) as client:
        assert_error(client.get(f"/{JS}"), 404, "not_found")


def test_symlink_escape_is_rejected(visual_fixture, app_settings, build, tmp_path):
    private = tmp_path / "private.css"
    private.write_text("private", encoding="utf-8")
    asset = build / CSS
    asset.unlink()
    try:
        asset.symlink_to(private)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows has not granted symbolic link creation.")
    with pytest.raises(FrontendBuildError, match="contain links"):
        visual_fixture(app_settings, build)


@pytest.mark.skipif(os.name != "nt", reason="Windows directory reparse point")
def test_windows_junction_escape_is_rejected(visual_fixture, app_settings, build, tmp_path):
    from _winapi import CreateJunction

    app, _, _, _ = visual_fixture(app_settings, build)
    private = tmp_path / "private"
    assets = build / "assets"
    assets.rename(private)
    CreateJunction(str(private), str(assets))
    try:
        with pytest.raises(FrontendBuildError, match="contain links"):
            visual_fixture(app_settings, build)
        with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234)) as client:
            assert_error(client.get(f"/{JS}"), 404, "not_found")
    finally:
        assets.rmdir()


def test_cli_rejects_bad_frontend_option(tmp_path):
    from typer.testing import CliRunner

    from ict_pipeline.cli import app

    command = ["--workspace", str(tmp_path / "model"), "serve", "--frontend-dist", str(tmp_path / "missing")]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2 and "requires --app-root" in result.output
    result = CliRunner().invoke(app, [*command, "--app-root", str(tmp_path / "app")])
    assert result.exit_code == 2 and "Vite build first" in result.output


def test_reverse_proxy_request_boundary(visual_fixture, app_settings, build):
    from ict_pipeline.api.settings import PROXY_TOKEN_HEADER, ReverseProxySettings

    host = "inspection.example.com"
    origin = f"https://{host}"
    token = "c" * 64
    proxy = ReverseProxySettings(host, token)
    assert token not in repr(proxy)
    with pytest.raises(ValueError, match="loopback bind"):
        visual_fixture(app_settings, build, reverse_proxy=proxy)
    app, initialized, _, _ = visual_fixture(app_settings, build, reverse_proxy=proxy, loopback_only=True)
    trusted = {PROXY_TOKEN_HEADER: token}
    forwarded = {"X-Forwarded-For": "127.0.0.1", "X-Forwarded-Proto": "https", "X-Forwarded-Host": host,
                 "Forwarded": f"for=127.0.0.1;host={host};proto=https"}

    with TestClient(app, base_url=f"https://{host}", client=("127.0.0.1", 1234)) as client:
        assert client.get("/", headers=trusted).status_code == 200
        asset = client.get(f"/{JS}", headers={**trusted, "Host": f"{host}:443"})
        assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert client.get("/api/v1/system", headers=trusted).headers["cache-control"] == "no-store"
        for path in ("/.env.local", "/db/inspection.sqlite3", "/models/detection/checkpoint.pt",
                     "/assets/%2e%2e/index.html"):
            assert_error(client.get(path, headers=trusted), 404, "not_found")
        for headers in (
            forwarded,
            {**trusted, **forwarded, "Host": "untrusted.invalid"},
            {**trusted, "Origin": "null"},
            {**trusted, "Origin": f"http://{host}"},
            {PROXY_TOKEN_HEADER: "wrong"},
            [(PROXY_TOKEN_HEADER, token), (PROXY_TOKEN_HEADER, token)],
            [*trusted.items(), ("Origin", origin), ("Origin", "https://other.example.com")],
        ):
            denied = client.get("/ready", headers=headers)
            assert_error(denied, 403, "proxy_access_required")
            assert token not in denied.text

        for path in ("/api/v1/products", "/v1/predictions"):
            for headers in (trusted, {**trusted, **forwarded, "Origin": "https://untrusted.invalid"}):
                assert_error(client.post(path, json={}, headers=headers), 403, "proxy_access_required")
        assert login(client, origin=origin, request_headers=trusted).status_code == 200
        same_origin = {**trusted, "Origin": origin}
        assert client.post("/api/v1/products", json={"code": "PCB", "name": "Board"},
                           headers=same_origin).status_code == 201
        assert_error(client.post("/v1/predictions", files={"image": ("big.png", b"x" * 3000)},
                                 headers=same_origin), 413, "request_too_large")

        external = TestClient(app, base_url=f"https://{host}", client=("192.0.2.2", 1234))
        assert_error(external.get("/ready", headers={**trusted, **forwarded}), 403, "proxy_access_required")
    assert initialized == [True]


def test_cli_reverse_proxy_requires_explicit_configuration(tmp_path):
    from typer.testing import CliRunner

    from ict_pipeline.cli import app

    token_file = tmp_path / "proxy-token"
    token_file.write_text("malformed-secret", encoding="ascii")
    options = ["serve", "--app-root", str(tmp_path / "app"), "--public-host", "inspection.example.com"]
    runner = CliRunner()
    for extra in ([], ["--proxy-token-file", str(token_file), "--host", "0.0.0.0"]):
        result = runner.invoke(app, [*options, *extra])
        assert result.exit_code == 2 and "127.0.0.1 bind" in result.output
    result = runner.invoke(app, [*options, "--proxy-token-file", str(token_file)])
    assert result.exit_code == 2 and "32-byte lowercase hex" in result.output
    assert "malformed-secret" not in result.output


def test_cli_sets_torch_cpu_threads_before_serving(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import uvicorn
    from typer.testing import CliRunner

    from ict_pipeline.cli import app

    calls = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        set_num_threads=lambda value: calls.append(("intra-op", value)),
        set_num_interop_threads=lambda value: calls.append(("inter-op", value)),
        get_num_threads=lambda: 3,
        get_num_interop_threads=lambda: 1,
    ))
    monkeypatch.setattr(uvicorn, "run", lambda _app, **options: calls.append(("workers", options["workers"])))
    result = CliRunner().invoke(app, ["--workspace", str(tmp_path), "serve", "--bundle", "fixture",
                                    "--torch-intraop-threads", "3", "--torch-interop-threads", "1"])
    assert result.exit_code == 0, result.output
    assert "intra-op=3, inter-op=1" in result.output
    assert calls == [("inter-op", 1), ("intra-op", 3), ("workers", 1)]
