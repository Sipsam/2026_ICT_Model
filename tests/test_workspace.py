from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT
from types import SimpleNamespace
from uuid import UUID

import pytest

from ict_pipeline.config.settings import SetupError
from ict_pipeline.config.storage import load_core_config
from ict_pipeline.evaluation.contracts import Preprocessing, normalize_prediction
from ict_pipeline.models.contracts import ModelName
from ict_pipeline.models.dataset import Sample
from ict_pipeline.pipeline import store
from ict_pipeline.workspace import Workspace, atomic_write_json, digest_json, fingerprint_path, new_run_id, validate_run_id


def test_paths_and_run_ids_do_not_create_workspace(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "new")
    run_id = new_run_id()
    assert UUID(run_id).version == 4
    assert validate_run_id(run_id) == run_id
    assert workspace.path(f"runs/{run_id}/run.json", writable=True) == workspace.root / "runs" / run_id / "run.json"
    assert not workspace.root.exists()
    for invalid in ("00000000-0000-4000-8000-00000000000A", UUID(int=0).hex, "../run"):
        with pytest.raises(ValueError, match="UUIDv4"):
            validate_run_id(invalid)


@pytest.mark.parametrize("relative", ["../escape", "runs/../escape", "/tmp", r"C:relative", r"\\host\share", "run:stream",
                                     "runs/CON.txt", "runs/trailing.", "runs//file"])
def test_nonportable_paths_are_rejected(tmp_path: Path, relative: str) -> None:
    with pytest.raises(ValueError, match="portable"):
        Workspace(tmp_path).path(relative)


@pytest.mark.parametrize("relative", ["data/raw/input", "data/extracted", "outputs/final/record", "data", "DATA/RAW"])
def test_protected_write_paths_are_rejected(tmp_path: Path, relative: str) -> None:
    workspace = Workspace(tmp_path)
    workspace.path(relative)
    with pytest.raises(ValueError, match="protected"):
        workspace.path(relative, writable=True)
    with pytest.raises(ValueError, match="protected"):
        Workspace(workspace.root / "data" / "raw" / "nested").path("runs/file", writable=True)


def test_links_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ValueError, match="links or junctions"):
        Workspace(root).path("escape/run.json", writable=True)


def test_reparse_point_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = Workspace(tmp_path)
    junction = workspace.root / "junction"
    original = Path.lstat

    def lstat(path: Path):
        if path == junction:
            return SimpleNamespace(st_mode=0, st_file_attributes=FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="links or junctions"):
        workspace.path("junction/run.json", writable=True)


def test_fingerprints_preserve_legacy_encoding(tmp_path: Path) -> None:
    (tmp_path / "sample.bin").write_bytes(b"sample")
    assert fingerprint_path(tmp_path) == "0fae2c330faa8b0640481b0b9a2004e2a7e05ffa8894def0cc84632d47904115"
    assert digest_json({"b": 2, "a": 1}) == "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
    assert store.fingerprint_path is fingerprint_path
    assert store.digest_json is digest_json


def test_detector_normalization_preserves_coordinate_and_class_contract(tmp_path: Path) -> None:
    sample = Sample(tmp_path / "sample.jpg", 20, 10, ())
    preprocessing = Preprocessing((20, 10), (32, 32), "letterbox")
    prediction = normalize_prediction(
        ModelName.YOLO, sample, [(-1.0, 1.0, 10.0, 11.0)], [0], [0.9], preprocessing,
    )
    assert prediction.boxes == ((0.0, 1.0, 10.0, 10.0),)
    assert prediction.class_ids == (1,)
    assert prediction.preprocessing == preprocessing


def test_atomic_replacement_preserves_original_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = store.RunStore(tmp_path, "sample")
    target = run.directory / "run.json"
    with run.lock():
        with run.inspect() as active:
            assert active
        run.write_json("run.json", {"value": 1})
        original = target.read_bytes()

        def fail_replace(self: Path, destination: Path) -> None:
            raise OSError("simulated replace failure")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", fail_replace)
            with pytest.raises(OSError, match="simulated replace failure"):
                atomic_write_json(target, {"value": 2})
        assert target.read_bytes() == original
        assert list(run.directory.glob("*.partial")) == []
        atomic_write_json(target, {"value": 2})
        assert target.read_bytes() == b'{\n  "value": 2\n}\n'
    with run.inspect() as active:
        assert not active


def test_core_settings_precedence(tmp_path: Path) -> None:
    assert load_core_config(tmp_path, environ={}, overrides={}).resources.device == "auto"
    config = tmp_path / "core.yaml"
    config.write_text("workspace: yaml-root\nresources: {device: cuda, workers: 2}\n", encoding="utf-8")
    yaml_settings = load_core_config(tmp_path, config_path=Path("core.yaml"), environ={}, overrides={})
    assert yaml_settings.resources.device == "cuda"
    settings = load_core_config(
        tmp_path, config_path=Path("core.yaml"),
        environ={"ICT_WORKSPACE": "env-root", "ICT_DEVICE": "cuda:3"},
        overrides={"device": "cpu"},
    )
    assert settings.workspace == "env-root"
    assert settings.resources.device == "cpu"
    assert settings.resources.workers == 2


@pytest.mark.parametrize("content", [
    "resources: {device: secret-token}",
    "resources: {batch_size: 0}",
    "resources: {workers: '1'}",
    "secret-token: password",
    "resources: {secret-token: password}",
    "resources: [secret-token]",
    "resources: [secret-token",
])
def test_core_settings_reject_invalid_input_without_echo(tmp_path: Path, content: str) -> None:
    config = tmp_path / "core.yaml"
    config.write_text(content, encoding="utf-8")
    with pytest.raises(SetupError) as error:
        load_core_config(tmp_path, config_path=config, environ={}, overrides={})
    assert "secret-token" not in str(error.value)
    assert "password" not in str(error.value)

