"""HTTP limits, lifecycle and failure mapping through the real visual ASGI app."""

import json
import socket
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("fastapi", minversion="0.139")
pytest.importorskip("httpx")
pytest.importorskip("python_multipart", minversion="0.0.27")

from fastapi.testclient import TestClient

from ict_pipeline.api import visual_app
from ict_pipeline.config.settings import ResourceSettings
from ict_pipeline.inspection.contracts import VisualError
from ict_pipeline.inspection.visual import VisualInspector
from ict_pipeline.inspection.visual_artifacts import ScorePolicy
from ict_pipeline.inspection.visual_config import VisualConfig
from ict_pipeline.models.detection.prediction import Transform
from ict_pipeline.models.registry import DetectionModel
from ict_pipeline.workspace import Workspace

SINGLE = "/v1/predictions"
BATCH = f"{SINGLE}/batch"
PIN = "a" * 64


def jpeg_or_png(fmt="PNG", size=(12, 8), **options):
    output = BytesIO()
    Image.new("RGB", size).save(output, format=fmt, **options)
    return output.getvalue()


@pytest.fixture
def visual_fixture(tmp_path, monkeypatch):
    return make_visual_fixture(tmp_path, monkeypatch)


def make_visual_fixture(tmp_path, monkeypatch, *, capture_delay=0):
    started, release = Event(), Event()
    config = VisualConfig.model_validate({
        "draft": "data/interim/fixture", "dataset_identity": PIN,
        "detector": {"run": "runs/detection", "sha256": PIN, "task": "defect_aware"},
        "classifier": {"run": "runs/classifier", "sha256": PIN},
        "anomaly": {"run": "runs/anomaly", "sha256": PIN},
        "profile": {"max_bytes": 1000, "max_pixels": 180},
        "fusion": {"detection_raw_floor": 0.001, "max_rois": 4, "threshold_source": "fixture",
                   "detection_defect_raw_threshold": 0.7},
    })

    def capture(pixels, request_id, **options):
        if capture_delay:
            sleep(capture_delay)
        if request_id == "blocked":
            started.set()
            assert release.wait(5)
        if request_id == "failed":
            raise RuntimeError("D:/sensitive/path")
        assert pixels.mode == "RGB"
        return [([0, 0, 4, 4], 3, 0.8)], Transform(pixels.size, pixels.size, pixels.size, (0, 0), "stretch")

    def broken(*args):
        raise RuntimeError("D:/sensitive/path")

    resources = ResourceSettings(device="cpu")
    detector = SimpleNamespace(device="cpu", name=DetectionModel.FASTER_RCNN,
                               config=SimpleNamespace(task="defect_aware"), capture=capture)
    model = SimpleNamespace(device="cpu", predict=broken)
    predictors = {"detection": detector, "classification": model, "anomaly": model}
    inspector = VisualInspector(config, resources, predictors, {key: ScorePolicy() for key in predictors}, {})
    manifest = SimpleNamespace(
        schema_version=1, bundle_id=PIN, engine="architecture-d-visual-v1", profile_identity=PIN,
        components={}, exposure={"shared_protocol_verified": False}, research_only=True, deployment_eligible=False,
    )
    initialized = []

    def load(*args):
        initialized.append(True)
        return manifest, inspector

    monkeypatch.setattr(visual_app, "load_bundle", load)
    def create(app_settings=None, frontend_dist=None, **options):
        app = visual_app.create_visual_app(Workspace(tmp_path / "model"), "ignored", resources,
                                           limits=visual_app.VisualUploadSettings(max_dimension=20, max_batch_size=2,
                                                                                   max_request_bytes=2048),
                                           app_settings=app_settings, frontend_dist=frontend_dist, **options)
        return app, initialized, started, release

    return create


@pytest.fixture
def service(visual_fixture):
    return visual_fixture()

def upload(client, data=None, *, request_id="partial", **details):
    return client.post(SINGLE, files={"image": ("../../private.png", jpeg_or_png() if data is None else data)},
                       data={"details": json.dumps({"request_id": request_id, **details})})


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    message = response.json()
    assert message["error"]["code"] == code
    assert message["request_id"] == response.headers["X-Request-ID"]
    assert "sensitive" not in response.text


def test_request_validation_and_openapi(service, tmp_path):
    app, _, _, _ = service
    with TestClient(app) as client:
        models = client.get("/v1/models").json()
        assert models["independent_system_evaluation"] is False
        assert "source_research_bundle_id" not in models
        doc = client.get("/openapi.json").json()
        operations = doc["paths"]
        schema = operations[SINGLE]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        assert schema["required"] == ["image"] and schema["properties"]["image"]["format"] == "binary"
        batch = operations[BATCH]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        assert batch["properties"]["images"]["maxItems"] == 2
        assert "VisualObject" in doc["components"]["schemas"]
        assert_error(upload(client, request_id="invalid\nid"), 422, "invalid_request")
        assert_error(upload(client, request_id="camera-\u2603"), 422, "invalid_request")
        assert_error(upload(client, path="../../private.png"), 422, "invalid_request")
        assert_error(upload(client, b""), 422, "invalid_image")
        assert_error(upload(client, b"\x89PNG\r\n\x1a\nbad"), 422, "invalid_image")
        assert_error(upload(client, jpeg_or_png("GIF")), 415, "unsupported_image_format")
        assert_error(upload(client, b"X" * 1001), 413, "image_too_large")
        assert_error(upload(client, jpeg_or_png(size=(15, 13))), 413, "image_dimensions_exceeded")
        assert_error(upload(client, jpeg_or_png(size=(21, 2))), 413, "image_dimensions_exceeded")
        exif = Image.Exif()
        exif[274] = 6
        assert_error(upload(client, jpeg_or_png("JPEG", exif=exif)), 422, "invalid_image")
        oversize = client.post(SINGLE, content=iter([b"x" * 1024] * 3),
                               headers={"Content-Type": "multipart/form-data; boundary=x",
                                        "Content-Length": "10"})
        assert_error(oversize, 413, "request_too_large")
        assert_error(upload(client, b"X" * 2048), 413, "request_too_large")
        assert_error(client.post(BATCH, files=[("images", ("a.png", b"x"))] * 3), 400, "malformed_request")
        assert_error(upload(client, request_id="failed"), 500, "prediction_failed")
        response = upload(client)
        assert response.status_code == 200, response.text
        assert response.json()["state"] == "defective" and response.json()["execution"] == "incomplete"
        assert response.json()["objects"][0]["decision"]["defect_type"] == "short"
        assert "sensitive" not in response.text
        assert not list(tmp_path.iterdir())


def test_serial_admission_and_shutdown(service):
    app, initialized, started, release = service
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        processing = pool.submit(upload, client, request_id="blocked")
        try:
            assert started.wait(5)
            assert client.get("/ready").status_code == 200
            assert_error(upload(client), 429, "busy")
        finally:
            release.set()
        assert processing.result(timeout=5).status_code == 200
        assert upload(client).status_code == 200
        assert len(initialized) == 1
    assert app.state.active is None and app.state.executor is None


@pytest.mark.parametrize("stage, code", [
    ("bundle", "incompatible_bundle"), ("classification", "model_initialization_failed"),
])
def test_startup_failure_keeps_health(stage, code, tmp_path, monkeypatch):
    def fail(*args):
        raise VisualError("failed", stage)

    monkeypatch.setattr(visual_app, "load_bundle", fail)
    app = visual_app.create_visual_app(Workspace(tmp_path), "missing", ResourceSettings())
    assert TestClient(app).get("/ready").status_code == 503
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json() == {"status": "not_ready", "bundle_id": None, "error": code}
        assert_error(client.get("/v1/models"), 503, code)
        assert_error(upload(client), 503, code)


def test_serve_cli_on_loopback(service, tmp_path, monkeypatch):
    import httpx
    import uvicorn
    from typer.testing import CliRunner

    from ict_pipeline.cli import app

    _, initialized, _, _ = service
    servers = []

    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

        def run(asgi, **options):
            assert options["host"] == "127.0.0.1" and options["port"] == port and options["workers"] == 1
            server = uvicorn.Server(uvicorn.Config(asgi, **options))
            servers.append(server)
            server.run(sockets=[listener])

        monkeypatch.setattr(uvicorn, "run", run)
        execution = pool.submit(CliRunner().invoke, app, [
            "--workspace", str(tmp_path), "serve", "--bundle", "fixture", "--port", str(port),
        ])
        try:
            deadline = monotonic() + 10
            while not (servers and servers[0].started) and not execution.done() and monotonic() < deadline:
                sleep(0.02)
            assert servers and servers[0].started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                assert client.get("/health").json() == {"status": "ok"}
                assert client.get("/ready").json()["bundle_id"] == PIN
                assert_error(client.get("/health", headers={"Host": "external.invalid"}), 403, "local_access_required")
                assert_error(client.get("/health", headers={"Origin": "https://external.invalid"}),
                             403, "local_access_required")
                assert upload(client).json()["state"] == "defective"
        finally:
            if servers:
                servers[0].should_exit = True
        assert execution.result(timeout=10).exit_code == 0
    assert len(initialized) == 1
