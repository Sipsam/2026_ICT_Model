"""Original-image prediction and validation shared by all prepared detectors."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import Literal

import torch
from PIL import Image

from ...data.model import Box, ImageSize
from ...data.prepared_dataset import DetectionImage, DetectionMode
from ...evaluation.contracts import EvaluationConfig, Prediction as EvaluationPrediction, Preprocessing
from ...evaluation.metrics import detection_metrics
from ...pipeline.store import RunStore
from ...workspace import Workspace, digest_json, validate_run_id
from ..checkpoint import load_verified
from ..contracts import TrainingError
from ..dataset import Object, Sample
from ..registry import DetectionModel, resolve_torch_device
from .config import DetectionConfig, backend_for
from .data import box_xywh, read_rgb


@dataclass(frozen=True)
class Detection:
    box: Box
    class_id: int
    class_name: str
    score: float


@dataclass(frozen=True)
class Transform:
    original_size: ImageSize
    resized_size: ImageSize
    input_size: ImageSize
    pad_left_top: tuple[int, int]
    resize: Literal["letterbox", "aspect_ratio", "stretch"]


@dataclass(frozen=True)
class Prediction:
    request_id: str
    model_id: DetectionModel
    task: DetectionMode
    class_order: tuple[str, ...]
    detections: tuple[Detection, ...]
    preprocessing: Transform


@dataclass(frozen=True)
class Predictor:
    adapter: object
    model: object
    name: DetectionModel
    config: DetectionConfig
    device: str
    checkpoint_sha256: str | None = None
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @torch.inference_mode()
    def capture(self, image: Image.Image, request_id: str, *, score_floor: float = 0.001
                ) -> tuple[tuple[tuple[Sequence[float], float, float], ...], Transform]:
        """Return native candidates in original-image coordinates before ICT clips or drops boxes."""
        if image.mode != "RGB" or not isinstance(request_id, str) or not request_id.strip():
            raise TrainingError("Detection prediction requires an original RGB image and request ID.")
        if not 0.001 <= score_floor <= 1:
            raise TrainingError("Detection score_floor must be between 0.001 and 1.")
        with self._lock:
            rows, resized, input_size, pad = self.adapter.predict(
                self.model, image, self.config, self.device, score_floor,
            )
            rows = tuple(rows)
        return rows, Transform(image.size, resized, input_size, pad, self.adapter.resize)

    def predict(self, image: Image.Image, request_id: str, *, score_floor: float = 0.001) -> Prediction:
        rows, preprocessing = self.capture(image, request_id, score_floor=score_floor)
        return self.from_capture(rows, preprocessing, request_id, score_floor)

    def from_capture(self, rows, preprocessing: Transform, request_id: str, score_floor: float) -> Prediction:
        width, height = preprocessing.original_size
        detections = []
        for box, category, score in rows:
            if (int(category) != category or not 0 <= category < len(self.config.classes)
                    or not 0 <= score <= 1 or not all(map(isfinite, box))):
                raise TrainingError("Detector returned an invalid class, box or score.")
            x1, y1, x2, y2 = box
            if x2 < x1 or y2 < y1:
                raise TrainingError("Detector returned reversed box coordinates.")
            x1, x2 = (min(max(x, 0), width) for x in (x1, x2))
            y1, y2 = (min(max(y, 0), height) for y in (y1, y2))
            if x2 > x1 and y2 > y1 and score >= score_floor:
                category = int(category)
                detections.append(Detection((x1, y1, x2, y2), category, self.config.classes[category], score))
        return Prediction(request_id, self.name, self.config.task, self.config.classes, tuple(detections), preprocessing)


def validate(predictor: Predictor, rows: tuple[DetectionImage, ...], check_budget) -> dict:
    samples, predictions, region_samples, region_predictions = [], {}, [], {}
    for row in rows:
        check_budget()
        image_id = row.image_id
        prediction = predictor.predict(read_rgb(row), image_id)
        image = Path(image_id)
        boxes = tuple(detection.box for detection in prediction.detections)
        categories = tuple(detection.class_id + 1 for detection in prediction.detections)
        scores = tuple(detection.score for detection in prediction.detections)
        transform = prediction.preprocessing
        preprocess = Preprocessing(transform.original_size, transform.input_size, transform.resize)
        samples.append(Sample(image, *row.size, tuple(
            Object(target.category_index + 1, box_xywh(target.xyxy)) for target in row.targets
        )))
        predictions[image_id] = EvaluationPrediction(image_id, boxes, categories, scores, preprocess)
        if len(predictor.config.classes) > 1:
            region_samples.append(Sample(image, *row.size, tuple(Object(1, box_xywh(t.xyxy)) for t in row.targets)))
            region_predictions[image_id] = EvaluationPrediction(
                image_id, boxes, (1,) * len(boxes), scores, preprocess,
            )
    config = EvaluationConfig(confidence=predictor.config.confidence)
    metrics = detection_metrics(tuple(samples), predictions, config, classes=dict(enumerate(predictor.config.classes, 1)))
    region = detection_metrics(
        tuple(region_samples), region_predictions, config, classes={1: "inspection_region"},
    ) if region_samples else metrics
    for row in metrics["per_class"]:
        row["class_id"] -= 1
    metrics.update(localization_recall=region["recall"], missed_annotated_regions=region["fn"])
    return metrics


def read_run(run: Path) -> dict:
    try:
        validate_run_id(run.name)
        with RunStore(run.parent, run.name).inspect() as active:
            if active:
                raise TrainingError("The source detection run is active.")
            metadata = json.loads(Workspace(run).path("run.json").read_bytes())
        if (metadata["schema_version"] != 1 or metadata["run_id"] != run.name
                or digest_json(metadata["contract"]) != metadata["contract_fingerprint"]
                or metadata["model"] != metadata["contract"]["model"]
                or metadata["checkpoint_format"] != backend_for(DetectionModel(metadata["model"]["id"])).checkpoint_format):
            raise ValueError
        return metadata
    except (OSError, ValueError, TypeError, KeyError):
        raise TrainingError("Invalid or unreadable detection run metadata.") from None


def load_predictor(
    run: Path, *, checkpoint: Literal["best", "last"] = "best", device: str = "cpu",
    expected_sha256: str | None = None, expected_task: DetectionMode | None = None,
) -> Predictor:
    """Reconstruct the configured official model and load verified tensor-only weights."""
    metadata = read_run(run)
    if metadata["status"] not in ("completed", "interrupted") or checkpoint not in ("best", "last"):
        raise TrainingError("Prediction requires a published best or last detection checkpoint.")
    try:
        contract = metadata["contract"]
        name = DetectionModel(contract["model"]["id"])
        backend = backend_for(name)
        config = DetectionConfig.model_validate(contract["profile"]).resolved(name)
        if expected_task is not None and config.task != expected_task:
            raise TrainingError("The detection checkpoint uses a different detection task.")
        if (contract["model"]["libraries"] != backend.versions()
                or contract["class_order"] != list(config.classes)
                or contract["task"] != config.task
                or contract["model"]["architecture"] != backend.architecture.format(scale=config.scale)):
            raise ValueError
        record = metadata["checkpoints"][checkpoint]
        if expected_sha256 is not None and expected_sha256 != record["sha256"]:
            raise TrainingError("The detection checkpoint does not match the supplied SHA-256 pin.")
        payload = load_verified(run, record, backend.checkpoint_format, metadata["contract_fingerprint"],
                                artifact_kind="Detection")
        resolved = resolve_torch_device(torch, device, backend.devices)
        adapter = backend.load()
        if contract["preprocessing"] != adapter.preprocessing(config):
            raise ValueError
        model = adapter.build(config, resolved)
        adapter.state_model(model).load_state_dict(payload["model"], strict=True)
        return Predictor(adapter, model, name, config, resolved, record["sha256"])
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        raise TrainingError("Detection model, preprocessing or backend is incompatible with this run.") from None
