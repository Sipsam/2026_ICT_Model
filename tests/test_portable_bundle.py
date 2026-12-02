"""Portable artifact contracts with tiny files and mocked provider responses."""

import hashlib
import io
import zipfile
from email.message import Message

import pytest
from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.inspection import distribution as dist
from ict_pipeline.inspection import portable as portable
from ict_pipeline.inspection.bundle_selection import verify_selected_bundle
from ict_pipeline.workspace import Workspace, digest_json, json_artifact_bytes

HEX = "a" * 64
PROFILES = (portable.RuntimeProfile(
    system="Windows", machine="AMD64", python="3.11.9", device="cpu",
    libraries={"torch": "2.9.1+cpu", "torchvision": "0.24.1+cpu"},
),)


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    source = portable.PortableSource(
        bundle_id=HEX, manifest_sha256=HEX, dataset_identity=HEX,
        development_protocol_identity=HEX, exposure_fingerprint=digest_json({}),
    )
    files = {
        portable.USAGE: b"research only",
        portable.RECEIPT: json_artifact_bytes(
            {"source": source.model_dump(mode="json"), "result": "passed", "exposure": {}},
        ),
    }
    components = {}
    for key, name in portable.MODELS.items():
        reference = f"models/{key}/checkpoints/epoch-000001.pt"
        files[reference] = key.encode()
        files[f"models/{key}/runtime.json"] = b"{}"
        pin = hashlib.sha256(files[reference]).hexdigest()
        components[key] = {
            "id": name, "family": key, "epoch": 1, "sha256": pin, "reference": reference,
            "task": "inspection_region", "class_order": ["inspection_region"],
            "file": {"bytes": len(files[reference]), "sha256": pin},
            "score_contract": {"class_order": ["inspection_region"], "model": {"sha256": pin}},
        }
    config = portable.PortableConfig(
        dataset_identity=HEX, development_protocol_identity=HEX,
        detector=portable.PortableDetector(task="inspection_region", sha256=components["detection"]["sha256"]),
        fusion=portable.FusionPolicy(detection_raw_floor=0.001, max_rois=100),
        profile=portable.InspectionProfile(),
    )
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = portable.PortableManifest(
        portable_id=HEX, source=source, config=config, engine_code=portable.engine_code(),
        fusion_identity=digest_json(config.fusion.model_dump(mode="json")),
        profile_identity=digest_json(config.profile.model_dump(mode="json")),
        components=components, files={name: portable.file_record(root / name) for name in files},
        runtime_profiles=PROFILES,
    )
    manifest = manifest.model_copy(update={"portable_id": portable.identity(manifest)})
    raw = json_artifact_bytes(manifest.model_dump(mode="json"))
    (root / portable.MANIFEST).write_bytes(raw)
    (root / portable.SUMS).write_bytes(portable.checksums(manifest, raw))
    return root, manifest


@pytest.fixture
def archive(tmp_path, package):
    root, manifest = package
    path = tmp_path / "archive.zip"
    report = dist.create_archive(root, manifest.portable_id, path)
    from importlib.metadata import version

    settings = dist.Distribution(
        name="p0", release_version="1.0.0", application_version=version("ict-pipeline"),
        expected_bundle_id=manifest.portable_id, archive=portable.FileRecord.model_validate(report["archive"]),
        runtime_profiles=PROFILES,
        github_release_url="https://github.com/example/project/releases/download/v1.0.0/model.zip",
        google_drive_file="https://drive.google.com/file/d/3example_file_id/view",
    )
    return path, settings


def test_identity_pin_engine_and_files(monkeypatch, package):
    root, manifest = package
    raw = (root / portable.MANIFEST).read_bytes()
    assert portable.identity(manifest) == portable.identity(portable.PortableManifest.model_validate_json(raw))
    assert portable.verify_portable(root, manifest.portable_id) == manifest
    for pin, error in ((None, "pin_required"), (HEX, "identity_mismatch")):
        with pytest.raises(portable.PortableError, match=error):
            portable.verify_portable(root, pin)
    with monkeypatch.context() as m:
        m.setattr(portable, "engine_code", lambda: {})
        with pytest.raises(portable.PortableError, match="engine_incompatible"):
            portable.verify_portable(root, manifest.portable_id)
    checkpoint = root / manifest.components["anomaly"]["reference"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(portable.PortableError, match="integrity_failure"):
        portable.verify_portable(root, manifest.portable_id)
    checkpoint.unlink()
    with pytest.raises(portable.PortableError, match="file_missing"):
        portable.verify_portable(root, manifest.portable_id)


def test_local_install_default_and_explicit_failure(tmp_path, archive):
    path, settings = archive
    workspace = Workspace(tmp_path / "portable-only")
    with pytest.raises(portable.PortableError, match="default_bundle_missing"):
        dist.resolve_default(workspace, settings)
    installed, manifest = dist.install_archive(workspace, settings, path)
    assert dist.install_archive(workspace, settings, path)[0] == installed
    assert dist.download_install(workspace, settings, "drive", lambda *_: None)[0] == installed
    reference, pin = dist.resolve_default(workspace, settings)
    assert verify_selected_bundle(workspace, reference, pin) == manifest
    for invalid, code in ((reference, "pin_required"),
                          (f"{portable.PORTABLE_ROOT}/{HEX}/portable.json", "file_missing")):
        result = CliRunner().invoke(app, ["--workspace", str(workspace.root), "bundle", "verify", invalid]
                                    + ([] if code == "pin_required" else ["--expected-bundle-id", HEX]))
        assert result.exit_code == 1 and code in result.output
    result = CliRunner().invoke(app, ["--workspace", str(workspace.root), "bundle", "verify",
                                    f"outputs/bundles/{HEX}/bundle.json", "--expected-bundle-id", HEX])
    assert result.exit_code == 1 and "bundle_missing" in result.output
    invalid_research = CliRunner().invoke(app, ["--workspace", str(workspace.root), "bundle", "verify",
                                               "outputs/bundles/../bundle.json"])
    assert invalid_research.exit_code == 1 and "incompatible_bundle" in invalid_research.output


def test_wrong_archive_pin_and_expected_size(tmp_path, archive):
    path, settings = archive
    workspace = Workspace(tmp_path / "workspace")
    with pytest.raises(portable.PortableError, match="hash_mismatch"):
        dist.install_archive(workspace, settings.model_copy(update={
            "archive": settings.archive.model_copy(update={"sha256": HEX})}), path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(portable.PortableError, match="size_or_format_mismatch"):
        dist.install_archive(workspace, settings, path)


def test_install_checks_contents_before_publish(tmp_path, archive):
    path, settings = archive
    corrupted = tmp_path / "corrupted.zip"
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(corrupted, "w") as rewritten:
        for entry in original.infolist():
            data = original.read(entry)
            if entry.filename.endswith(".pt"):
                data = b"x" * len(data)
            rewritten.writestr(entry, data)
    workspace = Workspace(tmp_path / "workspace")
    settings = settings.model_copy(update={"archive": portable.file_record(corrupted)})
    with pytest.raises(portable.PortableError, match="portable_file_integrity_failure"):
        dist.install_archive(workspace, settings, corrupted)
    root = workspace.path(portable.PORTABLE_ROOT)
    assert not (root / settings.expected_bundle_id).exists()
    assert not any(root.glob(".ict-integrity-*"))


@pytest.mark.parametrize("name", ["../next", "/absolute", "D:/absolute", "prefix\\backslash", "a/NUL", "extra"])
def test_unsafe_or_unexpected_zip(tmp_path, package, name):
    root, manifest = package
    path = tmp_path / "archive.zip"
    dist.create_archive(root, manifest.portable_id, path)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(name, b"extraneous")
    with zipfile.ZipFile(path) as archive:
        with pytest.raises(portable.PortableError, match="unsafe_portable_zip_entry|inventory_mismatch"):
            dist._inventory(archive, manifest.portable_id)


@pytest.mark.parametrize("mode, error", [(0o120777, "unsafe"), (0o010600, "unsafe"), (0, "expansion")])
def test_special_entry_and_expansion(tmp_path, mode, error):
    path = tmp_path / "unsafe.zip"
    entry = zipfile.ZipInfo("extra")
    entry.create_system = 3
    entry.external_attr = mode << 16
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(dist.MAX_FILES + 1 if not mode else 1):
            entry.filename = f"extra-{index}"
            archive.writestr(entry, b"x")
    with zipfile.ZipFile(path) as archive:
        with pytest.raises(portable.PortableError, match=error):
            dist._inventory(archive, HEX)


def test_duplicate_zip_name(tmp_path):
    path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("portable.json", b"x")
        archive.writestr("PORTABLE.JSON", b"x")
    with zipfile.ZipFile(path) as archive:
        with pytest.raises(portable.PortableError, match="unsafe_portable_zip_entry"):
            dist._inventory(archive, HEX)


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.headers = Message()
        for name, value in headers.items():
            self.headers[name] = value
        self.status = status


class Provider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return next(self.responses)


@pytest.mark.parametrize("provider", ["github", "drive"])
def test_providers_resume_and_cache(tmp_path, monkeypatch, archive, provider):
    path, settings = archive
    body = path.read_bytes()
    cut = len(body) // 2
    opener = Provider([
        Response(body[:cut]),
        Response(body[cut:], 206, **{"Content-Range": f"bytes {cut}-{len(body)-1}/{len(body)}"}),
    ])
    monkeypatch.setattr(dist, "build_opener", lambda *_: opener)
    monkeypatch.setattr(dist, "sleep", lambda *_: None)
    monkeypatch.setenv("ICT_DRIVE_TOKEN", "mock-token")
    workspace = Workspace(tmp_path / "workspace")
    updates = []
    dest, _ = dist.download_install(workspace, settings, provider, lambda *event: updates.append(event))
    assert dest.exists() and len(opener.requests) == 2
    assert opener.requests[1].get_header("Range") == f"bytes={cut}-"
    assert updates[-1] == (len(body), len(body))
    if provider == "drive":
        assert opener.requests[0].get_header("Authorization") == "Bearer mock-token"
        assert "www.googleapis.com/drive/v3/files/3example_file_id" in opener.requests[0].full_url


def test_provider_rejects_html_and_unconfigured_link(tmp_path, monkeypatch, archive):
    _, settings = archive
    workspace = Workspace(tmp_path / "workspace")
    response = Response(b"<html>Login</html>", **{"Content-Type": "text/html"})
    monkeypatch.setattr(dist, "build_opener", lambda *_: Provider([response]))
    with pytest.raises(portable.PortableError, match="non_archive"):
        dist.download_install(workspace, settings, "github", lambda *_: None)
    with pytest.raises(portable.PortableError, match="not_configured"):
        dist.download_install(workspace, settings.model_copy(update={"github_release_url": None}),
                              "github", lambda *_: None)
    assert not list(workspace.root.glob("**/*.part"))


def test_provider_credentials_do_not_follow_redirects(monkeypatch, archive):
    from urllib.request import Request

    _, settings = archive
    monkeypatch.delenv("ICT_DRIVE_TOKEN", raising=False)
    monkeypatch.setenv("ICT_DRIVE_API_KEY", "mock-key")
    settings = settings.model_copy(update={"google_drive_file": settings.google_drive_file + "?resourcekey=0-key"})
    url, headers = dist._provider(settings, "drive")
    assert headers == {"X-Goog-Api-Key": "mock-key", "X-Goog-Drive-Resource-Keys": "3example_file_id/0-key"}
    req = Request(url, headers={"Range": "bytes=2048-"})
    for name, value in headers.items():
        req.add_unredirected_header(name, value)
    redirected = dist._HTTPSRedirect().redirect_request(
        req, None, 302, "Redirect", {}, "https://download.googleusercontent.com/path",
    )
    assert redirected.header_items() == [("Range", "bytes=2048-")]


def test_public_drive_download_confirmation(monkeypatch, archive):
    _, settings = archive
    monkeypatch.delenv("ICT_DRIVE_TOKEN", raising=False)
    monkeypatch.delenv("ICT_DRIVE_API_KEY", raising=False)
    url, headers = dist._provider(settings, "drive")
    assert url == "https://drive.usercontent.google.com/download?id=3example_file_id&export=download&confirm=t"
    assert headers == {}


@pytest.mark.parametrize("failure", [dist.ProviderUnavailable("offline"), portable.PortableError("hash_mismatch")])
def test_prepare_fallback_is_limited_to_provider_unavailability(tmp_path, monkeypatch, archive, failure):
    path, settings = archive
    workspace = Workspace(tmp_path / "workspace")
    calls = []

    def attempt(workspace, settings, provider, _progress):
        calls.append(provider)
        if provider == "github":
            raise failure
        return dist.install_archive(workspace, settings, path)

    monkeypatch.setattr(dist, "download_install", attempt)
    options = {"local": None, "provider": None, "nearby": tmp_path / "absent.zip",
               "progress": lambda *_: None, "status": lambda *_: None}
    if isinstance(failure, dist.ProviderUnavailable):
        target, manifest = dist.prepare_default(workspace, settings, **options)
        assert manifest.portable_id == settings.expected_bundle_id
        assert dist.prepare_default(workspace, settings, **options)[0] == target
        assert calls == ["github", "drive"]
    else:
        with pytest.raises(portable.PortableError, match="hash_mismatch"):
            dist.prepare_default(workspace, settings, **options)
        assert calls == ["github"]


def test_prepare_local_archive_and_explicit_provider_priority(tmp_path, monkeypatch, archive):
    path, settings = archive
    workspace = Workspace(tmp_path / "workspace")
    calls = []
    monkeypatch.setattr(dist, "download_install", lambda *_args: calls.append(_args[2]))
    options = {"local": None, "nearby": path, "progress": lambda *_: None, "status": lambda *_: None}
    dist.prepare_default(Workspace(tmp_path / "explicit"), settings, provider="drive", **options)
    assert calls == ["drive"]
    _, manifest = dist.prepare_default(workspace, settings, provider=None, **options)
    assert manifest.portable_id == settings.expected_bundle_id
    assert calls == ["drive"]


def test_explicit_cpu_cuda_wheel_pairs():
    expected = PROFILES[0].model_dump()
    cuda = {**expected, "system": "Linux", "machine": "x86_64", "device": "cuda", "cuda_build": "12.6",
            "cuda_name": "NVIDIA RTX A5000", "cuda_capability": (8, 6),
            "libraries": {"torch": "2.9.1+cu126", "torchvision": "0.24.1+cu126"}}
    assert portable.RuntimeProfile.model_validate(cuda).device == "cuda"
    for profile in ({**cuda, "libraries": expected["libraries"]},
                    {**expected, "libraries": cuda["libraries"]}, {**cuda, "cuda_build": "12.8"}):
        with pytest.raises(ValueError, match="Unsupported portable runtime"):
            portable.RuntimeProfile.model_validate(profile)


def test_predictor_rejects_runtime_before_deserializing(monkeypatch, package):
    pytest.importorskip("scipy")
    from ict_pipeline.config.settings import ResourceSettings
    from ict_pipeline.inspection import portable_predictors

    root, manifest = package
    other = PROFILES[0].model_copy(update={"python": "3.11.10"})
    monkeypatch.setattr(portable_predictors, "runtime_profile", lambda device: other)
    with pytest.raises(portable.PortableError, match="unsupported_portable_runtime"):
        portable_predictors.load_portable(root, ResourceSettings(device="cpu"), manifest.portable_id)


@pytest.mark.parametrize("family,method,params,threshold", [
    ("detection", "logistic", {"scale": 1., "slope": 1., "intercept": 0., "center": 0.}, 0.19429536184157603),
    ("classification", "temperature", {"temperature": 1.}, 0.90),
    ("anomaly", "logistic", {"scale": 1., "slope": 1., "intercept": 0., "center": 0.}, 0.7433697291566431),
])
def test_operating_point_projection(family, method, params, threshold):
    pytest.importorskip("scipy")
    from math import nextafter

    from ict_pipeline.inspection.portable_predictors import _binding

    policy_id = "b" * 64
    selected = {"decision": "score_gte_threshold", "threshold": threshold}
    component = {
        "calibration_fingerprint": HEX, "policy_fingerprint": policy_id, "target": {}, "method": method,
        "policy_selection": selected, "artifact_input_contract": "detector_generated_roi", "score_contract": {},
    }
    projection = {
        "calibration": {"artifact_fingerprint": HEX, "target": {}, "method": method, "parameters": params},
        "policy": {"artifact_fingerprint": policy_id, "calibration_fingerprint": HEX, "selected": selected},
        "predicted_roi": True,
    }
    binding = _binding(family, component, projection)
    assert binding.policy_signal(nextafter(threshold, 0.)) is False
    assert binding.policy_signal(threshold) is True
    assert binding.policy_signal(nextafter(threshold, 1.)) is True
    projection["policy"]["calibration_fingerprint"] = policy_id
    with pytest.raises(ValueError, match="operating policy"):
        _binding(family, component, projection)
