"""Step 3.1 contracts exercised through the real CPU backends and ICT CLI."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.data.image_contracts import DatasetPolicy
from ict_pipeline.data.model import DataError
from ict_pipeline.data.object_dataset import prepare_objects
from ict_pipeline.data.prepared_dataset import CLASSIFICATION_CLASSES, PreparedDataset
from ict_pipeline.models.contracts import ModelName, TrainingError
from ict_pipeline.models.registry import REGISTRY, AnomalyModel, ClassificationModel, DetectionModel
from ict_pipeline.workspace import Workspace, fingerprint_path

from test_image_dataset import policy, sample

DRAFT = "data/interim/roi-draft"


@pytest.fixture
def cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    timm = pytest.importorskip("timm")
    hub = pytest.importorskip("huggingface_hub")

    def offline(*args, **kwargs):
        pytest.fail("Classifier attempted an external weight download.")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", offline)
    monkeypatch.setattr(torchvision.models._api, "load_state_dict_from_url", offline)
    monkeypatch.setattr(hub, "hf_hub_download", offline)
    monkeypatch.setattr(timm.models._hub, "hf_hub_download", offline)
    monkeypatch.setattr(timm.models._builder, "load_state_dict_from_url", offline)
    monkeypatch.setattr("socket.socket.connect", offline)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield torch
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def prepared(tmp_path):
    categories = (7, 23, 24, 25, 27, 30, 8)
    colors = ("black", "red", "yellow", "blue", "green", "magenta", "black")
    for number, bg in enumerate(("white", "gray")):
        _, image, annotation = sample(tmp_path, f"panel-{number}", bg, categories, split=("train", "validation")[number])
        panel = Image.new("RGB", (32, 24), bg)
        draw = ImageDraw.Draw(panel)
        doc = json.loads(annotation.read_bytes())
        for index, (color, ann) in enumerate(zip(colors, doc["annotations"], strict=True)):
            left = 2 + index * 4
            draw.rectangle((left, 3, left + 3, 9), fill=color)
            draw.point((left, 3), fill="white")
            ann["bbox"] = [left, 3, 4, 7]
        panel.save(image)
        annotation.write_text(json.dumps(doc), encoding="utf-8")
    workspace = Workspace(tmp_path)
    prepare_objects(workspace, DatasetPolicy.model_validate_json(json.dumps(policy())), DRAFT, 0.5)
    return PreparedDataset(workspace, DRAFT)


def run_cli(prepared, model, profile, *, stage="smoke", runs="runs/roi", extra=(), accumulation=2, workers=0,
            batch_size=3):
    folder = prepared.workspace.root
    core = folder / "core.yaml"
    core.write_text(
        f"resources:\n  device: cpu\n  batch_size: {batch_size}\n  gradient_accumulation: {accumulation}\n  workers: {workers}\n",
        encoding="utf-8",
    )
    config = folder / "profile.yaml"
    config.write_text(profile, encoding="utf-8")
    return CliRunner().invoke(app, [
        "--workspace", str(folder), "--config", str(core), "train", "--model", model,
        "--dataset", DRAFT, "--expected-id", prepared.identity, "--stage", stage, "--profile", str(config),
        "--runs-dir", runs, "--approve-train", *extra,
    ])


def run_record(prepared, runs):
    (run,) = (prepared.workspace.root / runs).iterdir()
    return run, json.loads((run / "run.json").read_bytes())


def independent_evaluation(prepared, run, metadata, *, reuse=False):
    before = (run / "run.json").read_bytes()
    checkpoint = metadata["checkpoints"].get("best") or metadata["checkpoints"]["last"]
    options = ["--workspace", str(prepared.workspace.root), "--config", str(prepared.workspace.root / "core.yaml")]
    args = [*options, "evaluate", "--run", str(run), "--dataset", prepared.draft,
            "--expected-id", prepared.identity, "--artifact-sha256", checkpoint["sha256"]]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    path = Path(result.stdout.strip())
    report = json.loads(path.read_bytes())
    verified = runner.invoke(app, [*options, "evaluation", "verify", str(path)])
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.stdout)["verified_prediction_count"] == report["population"]["samples"]
    assert report["status"] == "completed" and report["research_only"]
    assert report["population"]["checkpoint_selection_overlap_groups"] > 0
    assert report["model"]["sha256"] == checkpoint["sha256"]
    assert report["timing"]["samples"] == report["predictions"]["count"]
    if reuse:
        reused = runner.invoke(app, [*args, "--reuse", str(path)])
        assert reused.exit_code == 0, reused.output
        copy = Path(reused.stdout.strip())
        second = json.loads(copy.read_bytes())
        assert second["timing"]["inference_calls"] == 0
        assert report["metrics"] == second["metrics"] and report["predictions"] == second["predictions"]
        comparison = runner.invoke(app, [*options, "compare", "--prepared", str(path), str(copy)])
        assert comparison.exit_code == 0, comparison.output
        assert len(json.loads(comparison.stdout)["evaluations"]) == 2
        isolated = runner.invoke(app, [*args, "--role", "calibration"])
        assert isolated.exit_code == 1 and "No eligible samples" in isolated.output
        assert len(list(path.parent.parent.glob("*/predictions.jsonl"))) == 1
        wrong_pin = [*args[:-1], "0" * 64, "--reuse", str(path)]
        rejected = runner.invoke(app, wrong_pin)
        assert rejected.exit_code == 1 and "SHA-256 pin" in rejected.output
        if report["model"]["family"] == "detection":
            profile = prepared.workspace.root / "evaluation.yaml"
            profile.write_text("confidence: 0.8\n", encoding="utf-8")
            new_confidence = runner.invoke(app, [*args, "--reuse", str(path), "--profile", str(profile)])
            assert new_confidence.exit_code == 0, new_confidence.output
            recalculated = json.loads(Path(new_confidence.stdout.strip()).read_bytes())
            assert recalculated["predictions"] == report["predictions"]
            assert recalculated["metrics"]["matching"]["operating_confidence"] == 0.8
            profile.write_text("score_floor: 0.01\n", encoding="utf-8")
            incompatible = runner.invoke(app, [*args, "--reuse", str(path), "--profile", str(profile)])
            assert incompatible.exit_code == 1 and "Prediction reuse requires" in incompatible.output
        attempts = [json.loads(item.read_bytes()) for item in path.parent.parent.glob("*/evaluation.json")]
        assert any(item["status"] == "failed" and item["failure"]["stage"] == "verification" for item in attempts)
        assert all("predictions" not in item for item in attempts if item["status"] == "failed")
    assert (run / "run.json").read_bytes() == before
    return report


@pytest.mark.cpu_classification
@pytest.mark.parametrize("name", tuple(ClassificationModel))
def test_cli_smoke_with_real_backbone_and_reload(prepared, cpu, monkeypatch, name):
    from ict_pipeline.models.roi import training
    from ict_pipeline.models.roi.adapter import logits
    from ict_pipeline.models.roi.checkpoint import backend_for
    from ict_pipeline.models.roi.config import ClassificationConfig
    from ict_pipeline.models.roi.prediction import load_predictor

    source_before = fingerprint_path(prepared.workspace.root / "data")
    crop = next(prepared.classification_view("validation"))
    with Image.open(crop.crop) as image:
        roi = image.copy()
    options = {"strategy": "partial", "train_blocks": (11,)} if name == ClassificationModel.DINOV3 else {}
    backend = backend_for(name)
    cpu.manual_seed(42)
    classifier, preprocess = backend.load().build(backend, ClassificationConfig(image_size=64, **options))
    assert isinstance(classifier.head, cpu.nn.Linear)
    assert classifier.head.out_features == 6
    assert classifier.parameter_counts()["trainable"] < classifier.parameter_counts()["total"]
    expected_trainable = {id(p) for p in classifier.head.parameters()}
    if options:
        expected_trainable.update(id(p) for p in classifier.model.blocks[11].parameters())
    assert {id(p) for p in classifier.model.parameters() if p.requires_grad} == expected_trainable
    classifier.train_mode()
    assert classifier.head.training and not classifier.model.training
    if options:
        assert classifier.model.blocks[11].training and not classifier.model.blocks[10].training
    initial = classifier.model.state_dict()
    trainable_names = {key for key, p in classifier.model.named_parameters() if p.requires_grad}
    observed = {}
    original_validate = training.validate_epoch

    def capture(model, *args, **kwargs):
        def check_forward(module, inputs):
            assert not module.training and not cpu.is_grad_enabled()

        with model.register_forward_pre_hook(check_forward):
            result = original_validate(model, *args, **kwargs)
        assert not any(module.training for module in model.modules())
        for key, value in model.state_dict().items():
            assert cpu.isfinite(value).all()
            if key not in trainable_names:
                assert cpu.equal(value, initial[key]), key
        assert any(not cpu.equal(value, initial[key]) for key, value in model.named_parameters() if key in trainable_names)
        with cpu.inference_mode():
            observed["logits"] = logits(model, preprocess.tensor(roi).unsqueeze(0))[0].tolist()
        return result

    monkeypatch.setattr(training, "validate_epoch", capture)
    args = "image_size: 64\nclass_weight: inverse_frequency\n"
    if options:
        args += "strategy: partial\ntrain_blocks: [11]\n"
    result = run_cli(prepared, name, args)
    assert result.exit_code == 0, result.output
    run, metadata = run_record(prepared, "runs/roi")
    assert metadata["status"] == "completed" and metadata["history"][0]["optimizer_steps"] == 2
    assert metadata["parameters"] == classifier.parameter_counts()
    assert metadata["contract"]["class_order"] == list(CLASSIFICATION_CLASSES)
    assert metadata["contract"]["cohorts"]["validation"]["objects"] == 7
    if name == ClassificationModel.EFFICIENTNET:
        evaluated = independent_evaluation(prepared, run, metadata, reuse=True)
        assert evaluated["population"]["samples"] == 7
        assert evaluated["metrics"]["confusion_matrix"] == metadata["history"][0]["validation"]["confusion_matrix"]
    assert sum(map(sum, metadata["validation_metrics"]["confusion_matrix"])) == 7
    assert metadata["train_class_weights"][0] == pytest.approx(7 / 12)
    assert metadata["train_class_weights"][1:] == pytest.approx([7 / 6] * 5)
    for role in ("best", "last"):
        predictor = load_predictor(run, checkpoint=role, expected_sha256=metadata["checkpoints"][role]["sha256"])
        prediction = predictor.predict(roi, "roi-1")
        assert prediction.roi_id == "roi-1" and prediction.model_id == name
        assert prediction.logits == pytest.approx(observed["logits"], abs=1e-7)
        assert sum(prediction.class_scores) == pytest.approx(1.0)
    assert fingerprint_path(prepared.workspace.root / "data") == source_before
    assert not list(run.rglob("*.partial"))
    if name == ClassificationModel.CONVNEXT:
        with (run / metadata["checkpoints"]["last"]["path"]).open("ab") as stream:
            stream.write(b"tampered checkpoint")
        with pytest.raises(TrainingError, match="fingerprint mismatch"):
            load_predictor(run, checkpoint="last")
    print(name, metadata["parameters"], metadata["history"][0]["train_loss"])


@pytest.mark.cpu_classification
def test_overfit_epoch_boundary_resume_matches_uninterrupted(prepared, cpu):
    from ict_pipeline.models.roi.checkpoint import load_verified

    name = ClassificationModel.CONVNEXT
    profile = (
        "image_size: 64\nepochs: 8\ntrain_limit: 7\nlr: 0.008\nwarmup_epochs: 1\n"
        "horizontal_flip: 0.5\nselect_by: loss\n"
    )
    paused = run_cli(prepared, name, profile, stage="overfit", runs="runs/paused", extra=("--stop-after-epoch", "2"))
    assert paused.exit_code == 0, paused.output
    source, original = run_record(prepared, "runs/paused")
    assert original["status"] == "interrupted" and original["checkpoints"]["last"]["epoch"] == 2
    resume = ("--resume-from", str(source))
    result = run_cli(prepared, name, profile, stage="resume", runs="runs/resumed", extra=resume)
    assert result.exit_code == 0, result.output
    uninterrupted = run_cli(prepared, name, profile, stage="overfit", runs="runs/full")
    assert uninterrupted.exit_code == 0, uninterrupted.output
    resumed, record = run_record(prepared, "runs/resumed")
    full, reference = run_record(prepared, "runs/full")
    assert record["status"] == "completed" and record["history"] == reference["history"]
    assert record["contract"] == reference["contract"] and record["contract"]["stage"] == "overfit"
    assert record["history"][-1]["train_loss"] < record["history"][0]["train_loss"] * 0.5
    assert record["validation_metrics"]["accuracy"] == 1
    left, right = (
        load_verified(path, info["checkpoints"]["last"], info["checkpoint_format"], info["contract_fingerprint"])
        for path, info in ((resumed, record), (full, reference))
    )
    assert all(cpu.equal(tensor, right["model"][key]) for key, tensor in left["model"].items())
    assert cpu.equal(left["rng"], right["rng"]) and left["scheduler"] == right["scheduler"]
    assert run_record(prepared, "runs/paused")[1] == original
    mismatch = run_cli(prepared, name, profile.replace("0.008", "0.003"), stage="resume", runs="runs/mismatch", extra=resume)
    assert mismatch.exit_code == 1 and "same dataset, model, profile, code and runtime" in mismatch.stderr
    assert run_record(prepared, "runs/mismatch")[1]["status"] == "failed"
    sentinel = prepared.workspace.root / "keep.txt"
    sentinel.write_text("outside the run", encoding="utf-8")
    original["checkpoints"]["unexpected"] = {"path": str(sentinel)}
    (source / "run.json").write_text(json.dumps(original), encoding="utf-8")
    invalid = run_cli(prepared, name, profile, stage="resume", runs="runs/invalid", extra=resume)
    assert invalid.exit_code == 1 and "valid best and last checkpoint records" in invalid.stderr
    assert sentinel.read_text(encoding="utf-8") == "outside the run"
    print("Overfit loss", record["history"][0]["train_loss"], record["history"][-1]["train_loss"])


@pytest.mark.cpu_classification
def test_full_tuning_updates_efficientnet_backbone_and_loads_pinned_local_state(prepared, cpu):
    from ict_pipeline.data.preprocessing.common import raw_file_sha256
    from ict_pipeline.models.roi.checkpoint import backend_for, load_verified
    from torchvision.models import efficientnet_v2_s

    name = ClassificationModel.EFFICIENTNET
    backend = backend_for(name)
    checkpoint = prepared.workspace.root / "local-fixture.pt"
    model = efficientnet_v2_s(weights=None)
    layer = next(iter(dict(model.named_parameters())))
    initial = dict(model.named_parameters())[layer].detach().clone()
    cpu.save(model.state_dict(), checkpoint)
    sha = raw_file_sha256(checkpoint)
    profile = (
        "image_size: 64\nstrategy: full\noptimizer: SGD\nbackbone_lr: 0.002\ninitialization: pretrained\n"
        "checkpoint:\n  source: local-fixture.pt\n  origin: synthetic-fixture\n  revision: fixture-v1\n"
        f"  sha256: '{sha}'\n  architecture: {backend.architecture}\n"
        f"  library_version: '{backend.versions()[backend.library]}'\n"
        f"  license: '{backend.weight_license}'\n  format: state_dict\n"
    )
    result = run_cli(prepared, name, profile, runs="runs/full-tuning")
    assert result.exit_code == 0, result.output
    run, info = run_record(prepared, "runs/full-tuning")
    assert info["parameters"]["total"] == info["parameters"]["trainable"] and info["parameters"]["frozen"] == 0
    assert info["history"][0]["learning_rates"] == [0.002, 0.001]
    assert info["contract"]["initialization"]["sha256"] == sha
    payload = load_verified(run, info["checkpoints"]["last"], info["checkpoint_format"], info["contract_fingerprint"])
    assert not cpu.equal(initial, payload["model"][layer])
    bad = run_cli(prepared, name, profile.replace(sha, "0" * 64), runs="runs/hash-mismatch")
    assert bad.exit_code == 1 and "SHA-256 mismatch" in bad.stderr


@pytest.mark.cpu_classification
def test_weighted_accumulation_matches_uneven_concatenated_batches(cpu):
    from ict_pipeline.models.roi.adapter import Classifier
    from ict_pipeline.models.roi.loop import train_epoch

    cpu.manual_seed(2)
    model = cpu.nn.Linear(3, 6)
    comparison = cpu.nn.Linear(3, 6)
    comparison.load_state_dict(model.state_dict())
    optimizer = cpu.optim.SGD(model.parameters(), lr=0.1)
    reference = cpu.optim.SGD(comparison.parameters(), lr=0.1)
    examples = cpu.randn(8, 3)
    labels = cpu.tensor([0, 1, 2, 2, 3, 4, 1, 5])
    weights = cpu.tensor([0.2, 2.5, 0.5, 2, 1, 1])
    batches = [{"image": examples[start:start + 3], "target": labels[start:start + 3]} for start in (0, 3, 6)]
    _, steps = train_epoch(
        Classifier(model, model, (model,), True), batches, optimizer, cpu.amp.GradScaler(enabled=False),
        weights, "cpu", "fp32", 2, lambda *_: None, lambda: None,
    )
    for start, end in ((0, 6), (6, 8)):
        reference.zero_grad(set_to_none=True)
        cpu.nn.functional.cross_entropy(comparison(examples[start:end]), labels[start:end], weight=weights).backward()
        reference.step()
    assert steps == 2
    for actual, expected in zip(model.parameters(), comparison.parameters(), strict=True):
        cpu.testing.assert_close(actual, expected)


@pytest.mark.cpu_classification
def test_input_contract_and_failure_status(prepared, cpu):
    from ict_pipeline.models.roi.checkpoint import backend_for
    from ict_pipeline.models.roi.config import ClassificationConfig
    from ict_pipeline.models.roi.data import CropDataset, load_views
    from ict_pipeline.models.roi.loop import loader
    from ict_pipeline.config.settings import ResourceSettings

    name = ClassificationModel.DINOV3
    backend = backend_for(name)
    adapter = backend.load()
    with pytest.raises(TrainingError, match="patch size"):
        adapter.validate(ClassificationConfig(image_size=65))
    with pytest.raises(TrainingError, match="block indices"):
        adapter.build(backend, ClassificationConfig(image_size=64, strategy="partial", train_blocks=(12,)))
    _, preprocessing = adapter.build(backend, ClassificationConfig(image_size=64))
    assert preprocessing.official_size == (256, 256)
    train, val = load_views(prepared)
    assert {row.class_index for row in train} == set(range(6))
    assert next(row.source.family_target for row in train if row.class_index == 4) == "missing_component"
    with pytest.raises(DataError, match="identity mismatch"):
        PreparedDataset(prepared.workspace, DRAFT, expected_identity="0" * 64)
    for field in ("image_id", "group_id"):
        invalid = replace(val[0], source=val[0].source.model_copy(update={field: getattr(train[0].source, field)}))
        with pytest.raises(DataError, match="crosses"):
            load_views(SimpleNamespace(classification_view=lambda role: train if role == "train" else (invalid, *val[1:])))
    plain = CropDataset(train, prepared.identity, "train", preprocessing)[0]["image"]
    flipped = CropDataset(train, prepared.identity, "train", preprocessing, 1.0)[0]
    assert not cpu.equal(plain, flipped["image"])
    stable = CropDataset(val, prepared.identity, "validation", preprocessing, 1.0)
    assert cpu.equal(stable[0]["image"], CropDataset(val, prepared.identity, "validation", preprocessing)[0]["image"])
    worker_batch = next(iter(loader(stable, ResourceSettings(device="cpu", workers=1), 42, train=False)))
    assert cpu.equal(worker_batch["image"][0], stable[0]["image"])
    assert flipped["dataset_identity"] == prepared.identity and flipped["role"] == "train"
    assert flipped["source_category"] == train[0].source.source_category
    assert plain.shape == (3, 64, 64) and plain[:, 32, 0].abs().max() < 0.02
    with pytest.raises(TrainingError, match="RGB"):
        preprocessing.tensor(Image.new("L", (10, 20)))
    train[0].crop.write_bytes(b"damaged")
    failed = run_cli(prepared, name, "image_size: 64\n", runs="runs/failed")
    assert failed.exit_code == 1 and "crop is missing, damaged" in failed.stderr
    run, info = run_record(prepared, "runs/failed")
    assert info["status"] == "failed" and not info["checkpoints"] and not list(run.rglob("*.partial"))
    train[0].crop.unlink()
    with pytest.raises(DataError, match="reference is missing"):
        PreparedDataset(prepared.workspace, DRAFT)


def test_registry_and_missing_class_metrics():
    from ict_pipeline.models.roi.metrics import summarize

    assert set(REGISTRY) == {*ModelName, *ClassificationModel, *DetectionModel, *AnomalyModel}
    assert [REGISTRY[name].data_format for name in ModelName] == ["yolo", "coco", "coco"]
    assert {REGISTRY[name].data_format for name in AnomalyModel} == {"anomaly_view"}
    confusion = [[0] * 6 for _ in range(6)]
    confusion[0][:2] = [3, 1]
    metrics = summarize(confusion, 0.4)
    assert metrics["macro_f1"] == pytest.approx(6 / 7)
    assert metrics["macro_f1_classes"] == 1 and metrics["per_class"]["cold_solder"]["f1"] is None
    assert metrics["known_defect_recall"] is None and metrics["false_negative_rate"] is None
    assert metrics["false_positive_rate"] == 0.25
