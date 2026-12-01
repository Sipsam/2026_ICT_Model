"""Training contract, hardware diagnostics and tiny CPU smoke tests."""

import csv
import importlib.util
import json
import os
from pathlib import Path
from shutil import copyfile
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from ict_pipeline.config.settings import Credentials
from ict_pipeline.data.preprocessing.convert import convert_detection
from ict_pipeline.data.preprocessing.policy import NAMES
from ict_pipeline.models.contracts import Checkpoints, ModelName, TrainConfig, TrainingError, TrainingRequest
from ict_pipeline.models.dataset import inspect_data
from ict_pipeline.models.registry import REGISTRY, resolve_device
from ict_pipeline.models.training import checkpoint_paths, execute_training, plan_training
from ict_pipeline.models.yolo import YoloAdapter
from ict_pipeline.pipeline.store import fingerprint_path


@pytest.fixture
def detection(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        fields = ["split", "sample_id", "decision", "use_for_detection", "image_path", "annotation_path"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for index, split in enumerate(("train", "train", "validation", "validation"), 1):
            stem = f"sample-{index}"
            image, annotation = f"{stem}.jpg", f"{stem}.json"
            width, height = 64, 48 if split == "validation" else 64
            Image.new("RGB", (width, height), (index * 37, 0, 0)).save(source / image)
            (source / annotation).write_text(json.dumps({
                "images": [{"id": 1, "file_name": image, "width": width, "height": height}],
                "annotations": [{"image_id": 1, "category_id": 30, "bbox": [8, 8, 24, 24]}] if index % 2 else [],
                "sensor_data": {"defect_detected": 1},
            }), encoding="utf-8")
            writer.writerow(dict(zip(fields, (split, stem, "candidate", "candidate", image, annotation))))
    result = tmp_path / "detection"
    convert_detection(source, manifest, result, image_mode="link")
    return result


def config_directory(tmp_path: Path, epochs: int = 1, *, save_period: int = 0) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    for model in ModelName:
        (folder / f"{model}.yaml").write_text(
            f"epochs: {epochs}\nbatch_size: 2\nimage_size: 64\nlr: 0.0001\nsave_period: {save_period}\n", encoding="utf-8",
        )
    return folder


def test_generated_formats_preserve_class_and_split(detection: Path) -> None:
    coco = inspect_data(detection, "coco", Credentials())
    yolo = inspect_data(detection, "yolo", Credentials())
    assert coco.split_fingerprints == yolo.split_fingerprints
    assert [sample.image.name for sample in coco.splits["train"].samples] == ["sample-1.jpg", "sample-2.jpg"]
    assert [sample.image.name for sample in coco.splits["val"].samples] == ["sample-3.jpg", "sample-4.jpg"]
    assert coco.splits["train"].samples[0].objects[0].category == len(NAMES)
    assert not coco.splits["train"].samples[1].objects
    assert yolo.splits["train"].annotations[0].read_text().split()[0] == str(len(NAMES) - 1)
    assert yolo.splits["train"].annotations[1].read_bytes() == b""


def test_duplicate_image_rejected(detection: Path) -> None:
    folder = detection / "coco" / "images"
    # Replace the converted hard link itself, leaving source bytes untouched.
    destination = folder / "val" / "sample-4.jpg"
    destination.unlink()
    copyfile(folder / "train" / "sample-1.jpg", destination)
    with pytest.raises(TrainingError, match="duplicate"):
        inspect_data(detection, "coco", Credentials())


def test_coco_training_rejects_train_without_objects(detection: Path) -> None:
    annotation = detection / "coco/annotations/instances_train.json"
    labels = json.loads(annotation.read_text(encoding="utf-8"))
    labels["annotations"] = []
    annotation.write_text(json.dumps(labels), encoding="utf-8")
    with pytest.raises(TrainingError, match="at least one labeled object in Train"):
        inspect_data(detection, "coco", Credentials())


def test_yolo_creates_writable_config_parent_before_import(
    detection: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "model"
    data = inspect_data(detection, "yolo", Credentials())
    adapter = YoloAdapter()

    def train(request: TrainingRequest, _directory: Path) -> Checkpoints:
        config_dir = Path(os.environ["YOLO_CONFIG_DIR"])
        assert config_dir == request.output / "ultralytics-config"
        assert config_dir.is_dir()
        return checkpoint_paths(ModelName.YOLO, request.output)

    monkeypatch.setattr(adapter, "_train", train)
    request = TrainingRequest(TrainConfig(), data, output, "cpu", lambda *_: None)
    assert adapter.train(request) == checkpoint_paths(ModelName.YOLO, output)


def fake_torch(*, cuda: bool = False, hip: bool = False, mps: bool = False, bf16: bool = False) -> ModuleType:
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: cuda, device_count=lambda: int(cuda), is_bf16_supported=lambda **_: bf16,
    )
    torch.version = SimpleNamespace(hip="mock" if hip else None)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
    return torch


@pytest.mark.parametrize(("name", "config", "hardware", "expected"), [
    (ModelName.YOLO, {"device": "auto"}, {"mps": True}, "mps"),
    (ModelName.FASTER_RCNN, {"device": "auto"}, {"mps": True}, "cpu"),
    (ModelName.RT_DETR, {"device": "rocm"}, {"hip": True, "cuda": True}, "cuda:0"),
    (ModelName.RT_DETR, {"device": "cuda", "precision": "bf16"}, {"cuda": True, "bf16": True}, "cuda:0"),
    (ModelName.YOLO, {"device": "cuda"}, {}, "CUDA is unavailable"),
    (ModelName.FASTER_RCNN, {"device": "mps"}, {"mps": True}, "does not support"),
    (ModelName.RT_DETR, {"device": "cpu", "precision": "fp16"}, {}, "Mixed precision requires"),
    (ModelName.RT_DETR, {"device": "cuda", "precision": "bf16"}, {"cuda": True}, "lacks native BF16"),
])
def test_hardware(
    name: ModelName, config: dict[str, str], hardware: dict[str, bool], expected: str,
) -> None:
    arguments = (fake_torch(**hardware), TrainConfig(**config), REGISTRY[name])
    if expected in {"cpu", "mps", "cuda:0"}:
        assert resolve_device(*arguments) == expected
    else:
        with pytest.raises(TrainingError, match=expected):
            resolve_device(*arguments)


def optional_runtime(name: ModelName) -> ModuleType:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    optional = {ModelName.YOLO: ("ultralytics",), ModelName.RT_DETR: ("transformers", "scipy")}
    for module in optional.get(name, ()):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    return torch


@pytest.mark.cpu_backend
@pytest.mark.parametrize("name", tuple(ModelName))
def test_resume_after_epoch_checkpoint(
    name: ModelName, detection: Path, tmp_path: Path,
) -> None:
    torch = optional_runtime(name)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg = config_directory(tmp_path, epochs=2)

    def interrupt(stage: str, done: int, _total: int) -> None:
        if stage.endswith("epoch checkpoint") and done == 1:
            raise KeyboardInterrupt

    try:
        plan = plan_training(tmp_path, (name,), detection, Path("runs"), cfg, None)
        with pytest.raises(KeyboardInterrupt):
            list(execute_training(plan, interrupt))
        previous = plan.destination / name
        assert json.loads((previous / "run.json").read_text())["status"] == "interrupted"
        before = fingerprint_path(previous)
        resumed = plan_training(tmp_path, (name,), detection, Path("runs"), cfg, previous)
        [(model, result)] = execute_training(resumed, lambda *_: None)
        assert model == name
        assert result.last.is_file() and result.best.is_file()
        assert fingerprint_path(previous) == before
        assert json.loads((resumed.destination / name / "run.json").read_text())["status"] == "completed"
    finally:
        torch.set_num_threads(threads)
