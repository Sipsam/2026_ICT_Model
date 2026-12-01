"""Offline checkpoint verification, strict transfer and detector CPU smoke tests."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ict_pipeline.config.settings import Credentials
from ict_pipeline.models import training
from ict_pipeline.models.contracts import ModelName, TrainConfig, TrainingError, TrainingRequest
from ict_pipeline.models.registry import Backend
from ict_pipeline.models.training import execute_training, plan_training
from ict_pipeline.models.weights import LAYOUTS, checkpoint_source, load_weights, transfer_state, verify_weights
from ict_pipeline.pipeline.store import digest_json
from test_training import config_directory, fake_torch
from test_training import detection as detection


def pretrained_profile(directory: Path, name: ModelName, path: Path, *,
                       file_format: str = "state_dict", library_version: str = "fixture") -> dict[str, Any]:
    profile = directory / f"{name}.yaml"
    previous = yaml.safe_load(profile.read_text(encoding="utf-8"))
    layout = LAYOUTS[name]
    values = {
        **previous, "initialization": "pretrained", "freeze_backbone": True,
        "fine_tuning": {"optimizer": "SGD", "lr": 0.0002, "momentum": 0.8, "weight_decay": 0.0},
        "checkpoint": {
            "source": path.name, "origin": "https://example.org/weights", "revision": "fixture-v1",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "license": "Apache-2.0",
            "architecture": layout.architecture, "library_version": library_version, "format": file_format,
        },
    }
    if file_format == "ultralytics_pickle":
        values["checkpoint"]["trusted_pickle"] = True
    profile.write_text(yaml.safe_dump(values), encoding="utf-8")
    return values


def test_checkpoint_configuration_rejects_unsafe_origins(tmp_path: Path) -> None:
    directory = config_directory(tmp_path)
    name = ModelName.YOLO
    local = directory / "weights.pt"
    local.touch()
    values = pretrained_profile(directory, name, local, file_format="ultralytics_pickle")
    values["checkpoint"]["trusted_pickle"] = False
    with pytest.raises(ValueError, match="explicit trusted_pickle"):
        TrainConfig.model_validate(values)
    values["checkpoint"].update(trusted_pickle=True, source="https://example.org/file.pt")
    with pytest.raises(TrainingError, match="local checkpoint file path"):
        checkpoint_source(name, TrainConfig.model_validate(values), directory, Credentials())
    values["checkpoint"].update(source=local.name, origin="https://username@example.org/file.pt")
    with pytest.raises(TrainingError, match="public HTTPS URL"):
        checkpoint_source(name, TrainConfig.model_validate(values), directory, Credentials())


def test_deserialization_uses_verified_copy_and_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    directory = config_directory(tmp_path)
    name = ModelName.YOLO
    local = directory / "weights.pt"
    local.write_bytes(b"pinned")
    values = pretrained_profile(directory, name, local)
    config = TrainConfig.model_validate(values)
    verified = verify_weights(name, config, local, {"ultralytics": "fixture"})
    request = TrainingRequest(config, SimpleNamespace(), tmp_path, "cpu", lambda *_: None, pretrained=verified)
    calls = []

    def reject(path: Path, *, map_location: str, weights_only: bool) -> None:
        assert path.parent.parent == tmp_path and path.read_bytes() == b"pinned"
        calls.append((map_location, weights_only))
        raise ValueError("private deserialization detail")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=reject))
    with pytest.raises(TrainingError, match="declared format"):
        load_weights(request)
    assert calls == [("cpu", True)]
    local.write_bytes(b"changed during startup")
    with pytest.raises(TrainingError, match="SHA-256 mismatch"):
        load_weights(request)
    assert len(calls) == 1 and not list(tmp_path.glob("init-*"))


def test_partial_transfer_rejects_unapproved_keys_before_loading(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 5)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    reports = []
    request = TrainingRequest(TrainConfig(), SimpleNamespace(), tmp_path, "cpu", lambda *_: None,
                              record_transfer=reports.append)
    with pytest.raises(TrainingError, match="incompatible"):
        transfer_state(
            model, {"weight": torch.zeros(4, 3), "other": torch.zeros(1)},
            {"weight": (5, 3), "bias": (5,)}, {"bias"}, request,
        )
    assert reports[0] == {
        "missing_keys": ["bias"], "unexpected_keys": ["other"], "incompatible_keys": ["weight"],
        "reset_keys": ["bias"], "restored_aliases": {},
    }
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())


def test_transfer_checks_explicit_legacy_tensor_renames(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 5)
    reports = []
    request = TrainingRequest(TrainConfig(), SimpleNamespace(), tmp_path, "cpu", lambda *_: None,
                              record_transfer=reports.append)
    source = {"legacy.weight": torch.ones(5, 3), "bias": torch.zeros(5)}
    shapes = {"weight": (5, 3), "bias": (5,)}
    renames = {"legacy.weight": "weight"}
    transfer_state(model, source, shapes, set(), request, renames=renames)
    assert reports[0]["missing_keys"] == ["weight"]
    assert reports[0]["unexpected_keys"] == ["legacy.weight"]
    assert reports[0]["renamed_keys"] == renames
    assert torch.equal(model.weight, source["legacy.weight"])
    with pytest.raises(TrainingError, match="incompatible"):
        transfer_state(model, {**source, "weight": torch.zeros(5, 3)}, shapes, set(), request, renames=renames)
    with pytest.raises(TrainingError, match="incompatible"):
        transfer_state(model, {**source, "legacy.weight": torch.ones(4, 3)}, shapes, set(), request, renames=renames)
    assert torch.equal(model.weight, source["legacy.weight"])


@pytest.mark.parametrize(
    "mode", ["legacy_scratch", "pre_storage", "pre_adaptive", "pre_optimization", "pre_roi", "pretrained"],
)
def test_revision_bound_resume_with_legacy_scratch_compatibility(
    detection: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    name = ModelName.FASTER_RCNN
    folder = config_directory(tmp_path, epochs=2)
    if mode != "legacy_scratch":
        path = folder / "weight.pth"
        path.write_bytes(b"pinned")
        pretrained_profile(folder, name, path)

    def train(request: TrainingRequest) -> training.Checkpoints:
        checkpoints = training.checkpoint_paths(name, request.output)
        for path in (checkpoints.last, checkpoints.best):
            path.write_bytes(b"fixture")
        request.record_metrics({"epoch": 2 if request.resume else 1})
        if request.resume is None:
            raise KeyboardInterrupt
        return checkpoints

    monkeypatch.setattr(training, "import_module", lambda _: fake_torch())
    monkeypatch.setattr(Backend, "versions", lambda _: {"torchvision": "fixture"})
    monkeypatch.setattr(Backend, "load", lambda _: SimpleNamespace(architecture=LAYOUTS[name].architecture, train=train))
    first = plan_training(tmp_path, (name,), detection, Path("runs"), folder, None)
    first = replace(first, dataset_revision={"fixture-revision": "one"})
    with pytest.raises(KeyboardInterrupt):
        list(execute_training(first, lambda *_: None))
    previous = first.destination / name
    contract_keys = (
        "schema_version", "model", "architecture", "configuration", "device", "dataset_format",
        "split_fingerprints", "annotation_fingerprint", "label_policy", "split_annotation_fingerprints",
        "libraries", "ict_pipeline", "code_fingerprints", "python", "system", "machine", "checkpoint_format",
        "library_license", "best_criterion", "dataset_revision", "profile_fingerprint",
    )
    if mode != "pretrained":
        path = previous / "run.json"
        metadata = json.loads(path.read_text())
        if mode not in ("pre_optimization", "pre_roi"):
            for key in ("workers", "gradient_accumulation"):
                del metadata["configuration"][key]
        metadata["code_fingerprints"].update(training._PRE_ROI_TRAINING[0])
        if mode != "pre_roi":
            metadata["code_fingerprints"].update(training._PREVIOUS_DATASET_CODES[0])
        if mode == "legacy_scratch":
            for key in ("initialization", "checkpoint", "fine_tuning", "freeze_backbone"):
                del metadata["configuration"][key]
            del metadata["code_fingerprints"]["weights.py"]
            metadata["code_fingerprints"].update(training._LEGACY_SCRATCH_CHANGES[1])
        else:
            predecessors = {
                "pre_storage": training.STORAGE_PREDECESSORS,
                "pre_adaptive": training.ADAPTIVE_PREDECESSORS,
                "pre_optimization": training._OPTIMIZATION_PREDECESSORS,
                "pre_roi": training._PRE_ROI_TRAINING,
            }[mode]
            metadata["code_fingerprints"].update(predecessors[-1])
            contract_keys += ("pretrained_weights", "initialization_mode")
        metadata["run_fingerprint"] = digest_json({key: metadata[key] for key in contract_keys})
        path.write_text(json.dumps(metadata), encoding="utf-8")
    retry = plan_training(tmp_path, (name,), detection, Path("runs"), folder, previous)
    with pytest.raises(TrainingError, match="original dataset"):
        list(execute_training(replace(retry, dataset_revision={"fixture-revision": "two"}), lambda *_: None))
    retry = plan_training(tmp_path, (name,), detection, Path("runs"), folder, previous)
    [(model, checkpoint)] = execute_training(replace(retry, dataset_revision=first.dataset_revision), lambda *_: None)
    assert model == name and checkpoint.last.is_file()
