"""Exercise offline asset publication and detector initialization without official bytes."""

import hashlib
import io
import json
import tarfile
import zipfile
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner
from test_roi_classification import cpu, prepared

from ict_pipeline.cli import app
from ict_pipeline.config.settings import Credentials
from ict_pipeline.data.preprocessing.common import raw_file_sha256
from ict_pipeline.models import pretrained_assets
from ict_pipeline.models.contracts import CheckpointConfig, TrainingError
from ict_pipeline.models.detection.config import DetectionConfig
from ict_pipeline.models.registry import REGISTRY, DetectionModel
from ict_pipeline.workspace import Workspace


def test_staging_checks_approval_reuse_and_tampering(tmp_path, monkeypatch):
    payload = b"publisher fixture"
    digest = hashlib.sha256(payload).hexdigest()
    asset = {**pretrained_assets.assets()["fasterrcnn-coco"], "bytes": len(payload),
             "publisher_fingerprint": f"sha256:{digest}"}
    monkeypatch.setattr(pretrained_assets, "assets", lambda: {asset["id"]: asset})
    calls = []

    def response(url, **_):
        calls.append(url)
        stream = io.BytesIO(payload)
        stream.geturl = lambda: url
        return stream

    monkeypatch.setattr(pretrained_assets, "urlopen", response)
    runner = CliRunner()
    command = ["--workspace", str(tmp_path), "weights"]
    fetch = [*command, "fetch", asset["id"]]
    assert runner.invoke(app, fetch).exit_code == 1
    assert runner.invoke(app, [*fetch, "--dry-run"]).exit_code == 0
    assert not calls and not (tmp_path / "weights").exists()
    result = runner.invoke(app, [*fetch, "--approve-download"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["local_sha256"] == digest
    asset["research_review"] = "Updated research-use review"
    result = runner.invoke(app, [*fetch, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["research_review"] == asset["research_review"]
    assert runner.invoke(app, [*fetch, "--approve-download"]).exit_code == 0
    assert calls == [asset["url"]]
    path, receipt = pretrained_assets.verify(Workspace(tmp_path), asset)
    assert "research_review" not in receipt["asset"]
    with pytest.raises(TrainingError, match="receipt or local payload fingerprint mismatch"):
        pretrained_assets.verify(Workspace(tmp_path), {**asset, "license": "Changed publisher license"})
    path.write_bytes(b"x" * len(payload))
    result = runner.invoke(app, [*fetch, "--approve-download"])
    assert result.exit_code == 1 and "fingerprint mismatch" in result.output
    assert calls == [asset["url"]]


def test_short_download_does_not_publish(tmp_path, monkeypatch):
    asset = pretrained_assets.assets()["fasterrcnn-coco"]
    stream = io.BytesIO(b"short fixture")
    stream.geturl = lambda: asset["url"]
    monkeypatch.setattr(pretrained_assets, "urlopen", lambda *_, **__: stream)
    with pytest.raises(TrainingError, match="size mismatch"):
        pretrained_assets.fetch(Workspace(tmp_path), asset)
    assert not list((tmp_path / pretrained_assets.ASSET_ROOT).iterdir())


@pytest.mark.parametrize("asset_id", ("fasterrcnn-coco", "efficientnetv2-s"))
def test_weights_profile_resolves_uncapped_template(tmp_path, monkeypatch, asset_id):
    import yaml

    asset = pretrained_assets.assets()[asset_id]
    pin = "a" * 64
    monkeypatch.setattr(pretrained_assets, "verify", lambda *_: (tmp_path / asset["filename"], {"local_sha256": pin}))
    backend = REGISTRY[asset["model"]]
    monkeypatch.setattr(type(backend), "versions", lambda _: {backend.library: "test-version"})
    template = Path(__file__).parents[1] / "configs" / "training" / "full" / f"{asset['model']}.yaml"
    command = ["--workspace", str(tmp_path), "weights", "profile", asset_id, str(template)]
    runner = CliRunner()
    assert runner.invoke(app, command).exit_code == 1
    result = runner.invoke(app, [*command, "--stage", "full"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load(result.stdout)
    assert "train_limit" not in config
    assert config["checkpoint"]["sha256"] == pin


@pytest.mark.parametrize("stage", ("pilot", "full"))
def test_efficientad_profile_requires_both_verified_payloads(tmp_path, monkeypatch, stage):
    catalog = pretrained_assets.assets()
    teacher, auxiliary = (catalog[key].copy() for key in ("efficientad-small", "imagenette2"))
    teacher_bytes, auxiliary_bytes = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(teacher_bytes, "w") as archive:
        archive.writestr(teacher["member"], b"teacher fixture")
    with tarfile.open(fileobj=auxiliary_bytes, mode="w:gz") as archive:
        for role in ("train", "val"):
            entry = tarfile.TarInfo(f"imagenette2/{role}/class/example.jpg")
            entry.size = 3
            archive.addfile(entry, io.BytesIO(b"rgb"))
    responses = {}
    for asset, source in ((teacher, teacher_bytes), (auxiliary, auxiliary_bytes)):
        payload = source.getvalue()
        asset.update(bytes=len(payload), publisher_fingerprint=f"sha256:{hashlib.sha256(payload).hexdigest()}")
        responses[asset["url"]] = payload

    def response(url, **_):
        stream = io.BytesIO(responses[url])
        stream.geturl = lambda: url
        return stream

    monkeypatch.setattr(pretrained_assets, "assets", lambda: {a["id"]: a for a in (teacher, auxiliary)})
    monkeypatch.setattr(pretrained_assets, "urlopen", response)
    monkeypatch.setattr(type(REGISTRY["efficientad"]), "versions", lambda _: {"anomalib": "2.6.2"})
    workspace = Workspace(tmp_path)
    pretrained_assets.fetch(workspace, teacher)
    templates = Path(__file__).parents[1] / "configs" / "training"
    template = (templates / "full" if stage == "full" else templates) / "efficientad.yaml"
    command = ["--workspace", str(tmp_path), "weights", "profile", "efficientad-small", str(template),
               "--profile-dir", str(tmp_path)]
    if stage == "full":
        command.extend(("--stage", stage))
    runner = CliRunner()
    assert runner.invoke(app, command).exit_code == 1
    images, receipt = pretrained_assets.fetch(workspace, auxiliary)
    assert not (images.parent / "val").exists()
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    profile = tmp_path / "efficientad.local.yaml"
    profile.write_text(result.stdout, encoding="utf-8")
    from ict_pipeline.models.anomaly.config import read_profile

    parsed = read_profile(profile)
    assert parsed.limits(stage) == ((None, None) if stage == "full" else (512, None))
    assert parsed.auxiliary.sha256 == receipt["local_sha256"]
    assert workspace.path(parsed.auxiliary.source) == images


def fixture_training(model, config, path, store, *, format="state_dict", sha=None):
    backend = REGISTRY[model]
    architecture = backend.architecture.format(scale=config.scale)
    version = backend.versions()[backend.library]
    spec = CheckpointConfig(
        source=path.name, origin="synthetic-fixture", revision="v1",
        sha256=sha or raw_file_sha256(path),
        license="Synthetic fixture", library_version=version, architecture=architecture,
        format=format, trusted_pickle=format == "ultralytics_pickle",
    )
    return SimpleNamespace(
        request=SimpleNamespace(config=config.model_copy(update={"checkpoint": spec}), model=model,
                                profile_directory=path.parent, credentials=Credentials()),
        metadata={"model": {"architecture": architecture, "backend_version": version}},
        store=SimpleNamespace(directory=store), resume=None, device="cpu",
    )


@pytest.mark.parametrize("name,scale", [(DetectionModel.YOLO, "s"), (DetectionModel.RF_DETR, "Small"),
                                         (DetectionModel.FASTER_RCNN, "resnet50_fpn_v2")])
def test_real_detector_tensor_layout_and_head_reset(tmp_path, cpu, name, scale):
    backend = REGISTRY[name]
    if find_spec(backend.library) is None:
        pytest.skip(f"Optional backend {backend.library} is unavailable.")
    adapter = backend.load()
    config = DetectionConfig(scale=scale, image_size=64).resolved(name)
    target = adapter.state_model(adapter.build(config, "cpu"))
    source = target.state_dict()
    source_omissions = []
    if name == DetectionModel.YOLO:
        source = adapter.build(config, "cpu", source_classes=80).state_dict()
    elif name == DetectionModel.RF_DETR:
        from rfdetr.config import TrainConfig
        from rfdetr.training import RFDETRModelModule

        settings = adapter.model_config(config, "cpu")
        settings.num_classes = 90
        source = RFDETRModelModule(settings, TrainConfig(dataset_dir="."), load_encoder_weights=False).model.state_dict()
        assert source.pop("_kp_active_mask").numel() == 0
        source_omissions = ["_kp_active_mask"]
    else:
        source = adapter._model(config.image_size, 91).state_dict()
    checkpoint = tmp_path / "fixture.pth"

    def save():
        cpu.save({"model": source} if name == DetectionModel.RF_DETR else source, checkpoint)

    save()
    training = fixture_training(name, config, checkpoint, tmp_path)
    loaded = adapter.state_model(adapter._initialize(training))
    transfer = training.metadata["weight_transfer"]
    assert transfer["loaded_tensors"] > 0 and transfer["reset_keys"]
    assert transfer["missing_keys"] == source_omissions
    assert transfer.get("defaulted_buffers", []) == source_omissions
    retained = next(key for key in source if key not in transfer["reset_keys"] and source[key].ndim == 4)
    assert cpu.equal(loaded.state_dict()[retained], source[retained])
    assert any(loaded.state_dict()[key].shape != source[key].shape for key in transfer["reset_keys"])

    if name == DetectionModel.YOLO:
        wrong_scale = fixture_training(name, config.model_copy(update={"scale": "n"}), checkpoint, tmp_path)
        with pytest.raises(TrainingError, match="architecture and source head"):
            adapter._initialize(wrong_scale)

    source.pop(retained)
    save()
    with pytest.raises(TrainingError, match="SHA-256 mismatch"):
        adapter._initialize(training)
    training = fixture_training(name, config, checkpoint, tmp_path)
    with pytest.raises(TrainingError, match="architecture and source head"):
        adapter._initialize(training)
    assert training.metadata["weight_transfer"]["missing_keys"] == sorted([*source_omissions, retained])
    if name == DetectionModel.YOLO:
        training = fixture_training(name, config, checkpoint, tmp_path, format="ultralytics_pickle")
        with pytest.raises(TrainingError, match="published SHA-256"):
            adapter._initialize(training)


def test_prepared_detection_dry_run_creates_no_run(prepared, cpu):
    pytest.importorskip("rfdetr")
    workspace = prepared.workspace.root
    profile = workspace / "rf.local.yaml"
    profile.write_text("scale: Small\nimage_size: 65\n", encoding="utf-8")
    runner = CliRunner()
    command = ["--workspace", str(workspace), "train", "--model", "rf_detr", "--dataset", prepared.draft,
               "--expected-id", prepared.identity, "--profile", str(profile), "--dry-run"]
    invalid = runner.invoke(app, command)
    assert invalid.exit_code == 1 and "image_size divisible by 32" in invalid.output
    profile.write_text("scale: Small\nimage_size: 64\n", encoding="utf-8")
    valid = runner.invoke(app, command)
    assert valid.exit_code == 0, valid.output
    assert json.loads(valid.stdout.splitlines()[-1])["status"] == "preflight_passed"
    assert not (workspace / "runs").exists()


def test_checked_in_pilot_templates_resolve():
    from ict_pipeline.models.anomaly.config import read_profile as anomaly
    from ict_pipeline.models.detection.config import read_profile as detection
    from ict_pipeline.models.registry import AnomalyModel, ClassificationModel
    from ict_pipeline.models.roi.config import read_profile as classification

    root = Path(__file__).parents[1] / "configs" / "training"
    for model in ClassificationModel:
        assert classification(root / f"{model}.yaml").train_cap("pilot")
    for model in DetectionModel:
        assert detection(root / f"{model}.yaml").resolved(model).limits("pilot")[0]
    for model in AnomalyModel:
        assert anomaly(root / f"{model}.yaml").resolved(model).limits("pilot")[0]
    assert detection(root / "rf_detr_large.yaml").resolved(DetectionModel.RF_DETR).image_size == 704
    assert anomaly(root / "efficientad_medium.yaml").resolved(AnomalyModel.EFFICIENTAD).scale == "medium"
    large = pretrained_assets.assets()["rf-detr-large"]
    assert REGISTRY[DetectionModel.RF_DETR].weight_for_scale("Large") == large["filename"]


def test_rf_detr_position_resize_requires_the_selected_native_grid(cpu):
    pytest.importorskip("rfdetr")
    from ict_pipeline.models.detection.rf_detr import POSITION_EMBEDDINGS, resize_pretrained_grid

    embeddings = cpu.arange(20, dtype=cpu.float32).reshape(1, 5, 4)
    state = {POSITION_EMBEDDINGS: embeddings, "other": embeddings}
    with pytest.raises(TrainingError, match="official grid"):
        resize_pretrained_grid(state, source_grid=3, target_grid=2)
    resize_pretrained_grid(state, source_grid=2, target_grid=3)
    assert state[POSITION_EMBEDDINGS].shape == (1, 10, 4)
    assert cpu.equal(state[POSITION_EMBEDDINGS][:, :1], embeddings[:, :1])
    assert state["other"] is embeddings


@pytest.mark.parametrize("baseline", ["step6", "pre_multiscale"])
def test_step6_resume_keeps_the_rest_of_the_contract_pinned(baseline):
    from ict_pipeline.models.readiness import PRE_MULTISCALE_CODE, STEP6_CODE, step6_resume_candidate

    file = "models/detection/rf_detr.py"
    known = STEP6_CODE if baseline == "step6" else PRE_MULTISCALE_CODE
    saved = {"development": {"identity": "original"}, "device": "cpu",
             "code": {file: known[file][1], "other.py": "unchanged"}}
    current = {**saved, "code": {file: "step7", "other.py": "unchanged",
                                  "models/detection/initialization.py": "new", "models/readiness.py": "new"}}
    assert step6_resume_candidate(current, saved) == saved
    assert step6_resume_candidate({**current, "device": "cuda:0"}, saved) != saved
    unrecognized = {**saved, "code": {**saved["code"], file: "unrecognized"}}
    assert step6_resume_candidate(current, unrecognized) != unrecognized
