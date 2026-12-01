"""Exercise Architecture D detectors through ICT using a synthetic PreparedDataset."""

import json

import pytest

from ict_pipeline.models.contracts import TrainingError
from ict_pipeline.models.registry import DetectionModel
from ict_pipeline.workspace import fingerprint_path

from test_roi_classification import cpu, independent_evaluation, prepared, run_cli, run_record


@pytest.mark.cpu_backend
@pytest.mark.parametrize("name, task", [
    (DetectionModel.FASTER_RCNN, "inspection_region"),
    (DetectionModel.FASTER_RCNN, "defect_aware"),
    (DetectionModel.YOLO, "inspection_region"),
    (DetectionModel.YOLO, "defect_aware"),
    (DetectionModel.RF_DETR, "inspection_region"),
    (DetectionModel.RF_DETR, "defect_aware"),
])
def test_detection_cpu(prepared, cpu, monkeypatch, name, task):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    if name == DetectionModel.YOLO:
        pytest.importorskip("ultralytics")
    if name == DetectionModel.RF_DETR:
        pytest.importorskip("rfdetr.training")
    from ict_pipeline.models.detection import training
    from ict_pipeline.models.detection.data import read_rgb
    from ict_pipeline.models.detection.prediction import load_predictor

    monkeypatch.setattr(training, "failure_message", lambda error, backend: f"{type(error).__name__}: {error}")

    observed = {}
    original_validate = training.validate

    def capture(predictor, rows, budget):
        observed["prediction"] = predictor.predict(read_rgb(rows[0]), "fixture")
        return original_validate(predictor, rows, budget)

    monkeypatch.setattr(training, "validate", capture)
    profile = f"task: {task}\nimage_size: 64\n"
    if name == DetectionModel.FASTER_RCNN:
        profile += "lr: 0.0001\n"
    before = fingerprint_path(prepared.workspace.root / "data/interim")
    result = run_cli(prepared, name, profile, accumulation=1, runs="runs/detection")
    if result.exit_code != 0:
        pytest.fail(result.output)
    run, record = run_record(prepared, "runs/detection")
    assert record["status"] == "completed"
    assert record["contract"]["task"] == task
    assert record["history"][0]["optimizer_steps"] > 0
    assert record["history"][0]["train_loss"] > 0
    assert set(record["checkpoints"]) == {"best", "last"}
    val = next(prepared.detection_view("validation", task))
    predictor = load_predictor(run, checkpoint="last", expected_sha256=record["checkpoints"]["last"]["sha256"])
    prediction = predictor.predict(read_rgb(val), "fixture")
    assert prediction == observed["prediction"]
    assert prediction.preprocessing.original_size == val.size
    assert len(prediction.class_order) == (1 if task == "inspection_region" else 7)
    assert fingerprint_path(prepared.workspace.root / "data/interim") == before
    assert not list(run.rglob("*.partial"))
    for detection in prediction.detections:
        x0, y0, x1, y1 = detection.box
        assert 0 <= x0 < x1 <= val.size[0] and 0 <= y0 < y1 <= val.size[1]
    best = load_predictor(run, checkpoint="best")
    assert best.predict(read_rgb(val), "fixture") == prediction
    with pytest.raises(TrainingError, match="supplied SHA-256 pin"):
        load_predictor(run, expected_sha256="0" * 64)
    with pytest.raises(TrainingError, match="different detection task"):
        load_predictor(run, expected_task="defect_aware" if task == "inspection_region" else "inspection_region")
    if name == DetectionModel.FASTER_RCNN and task == "inspection_region":
        evaluated = independent_evaluation(prepared, run, record, reuse=True)
        assert evaluated["population"]["samples"] == 1
        assert evaluated["metrics"]["background_verified"] is False
        assert evaluated["metrics"]["map50_95"] == record["validation_metrics"]["map50_95"]
        from typer.testing import CliRunner

        from ict_pipeline.cli import app

        cli = CliRunner().invoke(app, [
            "--workspace", str(prepared.workspace.root), "--config", str(prepared.workspace.root / "core.yaml"),
            "detect", str(val.image), "--run", str(run), "--request-id", "fixture",
            "--expected-sha256", record["checkpoints"]["best"]["sha256"],
        ])
        assert cli.exit_code == 0, cli.output
        payload = json.loads(cli.stdout)
        assert payload["task"] == task and payload["request_id"] == "fixture"
        assert [entry["box"] for entry in payload["detections"]] == [list(row.box) for row in prediction.detections]
    print(name, task, record["history"][0]["optimizer_steps"],
          record["history"][0]["train_loss"], record["history"][0]["validation_loss"])


@pytest.mark.cpu_backend
@pytest.mark.parametrize("name", tuple(DetectionModel))
def test_detection_resume(prepared, cpu, monkeypatch, name):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    if name == DetectionModel.YOLO:
        pytest.importorskip("ultralytics")
    if name == DetectionModel.RF_DETR:
        pytest.importorskip("rfdetr.training")
    from ict_pipeline.models.detection import training

    monkeypatch.setattr(training, "failure_message", lambda error, backend: f"{type(error).__name__}: {error}")
    profile = "image_size: 64\nepochs: 2\ntrain_limit: 1\n"
    if name == DetectionModel.FASTER_RCNN:
        profile += "lr: 0.0001\n"
    paused = run_cli(prepared, name, profile, stage="overfit", runs="runs/paused", accumulation=1,
                     extra=("--stop-after-epoch", "1"))
    assert paused.exit_code == 0, paused.output
    source, original = run_record(prepared, "runs/paused")
    assert original["status"] == "interrupted"
    resume = ("--resume-from", str(source))
    result = run_cli(prepared, name, profile, stage="resume", runs="runs/resumed", accumulation=1, extra=resume)
    assert result.exit_code == 0, result.output
    _, resumed = run_record(prepared, "runs/resumed")
    assert resumed["status"] == "completed"
    assert resumed["history"][0] == original["history"][0]
    assert [row["epoch"] for row in resumed["history"]] == [1, 2]
    print(name, "resume", [row["train_loss"] for row in resumed["history"]])
    incompatible = run_cli(prepared, name, profile + "task: defect_aware\n", stage="resume",
                           runs="runs/incompatible", accumulation=1, extra=resume)
    assert incompatible.exit_code == 1 and "incompatible" in incompatible.output
    _, failed = run_record(prepared, "runs/incompatible")
    assert failed["status"] == "failed"
    assert failed["checkpoints"] == {}


def test_backend_dataset_contract(prepared):
    from ict_pipeline.models.detection.data import coco_rows, export_coco, select_cohort, yolo_rows

    task = "defect_aware"
    cohort = select_cohort(prepared, task, (1, 1))
    row = cohort.train[0]
    targets = yolo_rows(row)
    assert [label for label, _ in targets] == [0, 1, 2, 3, 4, 5, 0]
    width, height = row.size
    for target, (_, (cx, cy, w, h)) in zip(row.targets, targets, strict=True):
        assert ((cx - w / 2) * width, (cy - h / 2) * height,
                (cx + w / 2) * width, (cy + h / 2) * height) == pytest.approx(target.xyxy)
    from ict_pipeline.data.prepared_dataset import DEFECT_CLASSES

    payload = coco_rows(cohort.train, DEFECT_CLASSES)
    assert payload["annotations"][4]["source_category_id"] == 27
    assert payload["annotations"][4]["category_id"] == 5
    assert payload["images"][0]["research_role"] == "train"
    assert payload["images"][0]["group_id"] != cohort.validation[0].targets[0].source.group_id
    cache = export_coco(prepared.workspace, cohort, prepared.identity, task, DEFECT_CLASSES)
    target = cache / "train/_annotations.coco.json"
    cached = json.loads(target.read_bytes())
    assert (target.parent / cached["images"][0]["file_name"]).resolve() == row.image
    assert cached["annotations"] == payload["annotations"]
    before = target.stat().st_mtime_ns
    assert export_coco(prepared.workspace, cohort, prepared.identity, task, DEFECT_CLASSES) == cache
    assert target.stat().st_mtime_ns == before
    assert len(list(cache.rglob("*.*"))) == 2


def test_training_excludes_mixed_review_images_without_removing_view_targets(prepared, monkeypatch):
    from dataclasses import replace

    from ict_pipeline.models.detection.data import select_cohort

    reference = prepared.detection_view
    candidate = next(reference("train", "defect_aware"))
    mixed = replace(candidate, pending=(candidate.targets[0].source,))

    def training_view(role, task):
        if role == "train":
            yield mixed
        yield from reference(role, task)

    monkeypatch.setattr(prepared, "detection_view", training_view)
    selected = select_cohort(prepared, "defect_aware", (1, 1))
    assert selected.train == (candidate,)
    assert mixed.targets == candidate.targets and mixed.background_verified is False


def test_yolo_odd_rectangular_coordinate_round_trip(cpu, monkeypatch):
    from io import BytesIO

    from PIL import Image

    monkeypatch.setenv("YOLO_OFFLINE", "true")
    pytest.importorskip("ultralytics")
    from ict_pipeline.models.detection.config import DetectionConfig
    from ict_pipeline.models.detection.prediction import Predictor
    from ict_pipeline.models.detection.yolo26 import YOLO26, load_backend

    load_backend()

    class KnownBox:
        end2end = True

        def eval(self):
            return self

        def __call__(self, tensor):
            assert tensor.shape == (1, 3, 64, 64)
            # The official letterbox scales 53 x 29 to 64 x 35 with 14 pixels of top padding.
            x, y = 64 / 53, 35 / 29
            return cpu.tensor([[
                [3 * x, 4 * y + 14, 47 * x, 27 * y + 14, 0.75, 0],
                [40, 20, 10, 40, 0.9, 0],
                [10, 40, 40, 20, 0.9, 0],
            ]]), None

    adapter = YOLO26()
    config = DetectionConfig(image_size=64)
    prediction = Predictor(adapter, KnownBox(), DetectionModel.YOLO, config, "cpu").predict(
        Image.new("RGB", (53, 29)), "coordinate-check",
    )
    assert prediction.preprocessing.resized_size == (64, 35)
    assert prediction.preprocessing.pad_left_top == (0, 14)
    assert len(prediction.detections) == 1
    assert prediction.detections[0].box == pytest.approx((3, 4, 47, 27))
    with pytest.raises(Image.UnidentifiedImageError):
        Image.open(BytesIO(b"broken JPEG"))


def test_faster_rcnn_native_coordinate_round_trip(cpu):
    from PIL import Image
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    from ict_pipeline.models.detection.config import DetectionConfig
    from ict_pipeline.models.detection.faster_rcnn import FasterRCNN
    from ict_pipeline.models.detection.prediction import Predictor

    class KnownBox:
        transform = GeneralizedRCNNTransform(64, 64, [0] * 3, [1] * 3).eval()

        def eval(self):
            return self

        def __call__(self, inputs):
            originals = [(29, 53)]
            resized, _ = self.transform(inputs)
            h, w = resized.image_sizes[0]
            x, y = w / 53, h / 29
            detections = [{"boxes": cpu.tensor([[3 * x, 4 * y, 47 * x, 27 * y]]),
                           "labels": cpu.tensor([1]), "scores": cpu.tensor([0.75])}]
            return self.transform.postprocess(detections, resized.image_sizes, originals)

    prediction = Predictor(FasterRCNN(), KnownBox(), DetectionModel.FASTER_RCNN, DetectionConfig(image_size=64), "cpu")
    result = prediction.predict(Image.new("RGB", (53, 29)), "coordinate-check")
    assert result.preprocessing.input_size == (64, 64)
    assert result.detections[0].box == pytest.approx((3, 4, 47, 27))
