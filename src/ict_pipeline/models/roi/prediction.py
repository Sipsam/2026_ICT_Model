"""Load a verified classifier for deterministic RGB ROI prediction."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch import nn

from ...data.prepared_dataset import CLASSIFICATION_CLASSES
from ...workspace import digest_json
from ..contracts import TrainingError
from ..registry import ClassificationModel, resolve_torch_device
from .adapter import logits
from .checkpoint import backend_for, load_verified, model_record, read_run
from .config import ClassificationConfig
from .data import Preprocessing


@dataclass(frozen=True)
class Prediction:
    roi_id: str
    model_id: str
    class_order: tuple[str, ...]
    logits: tuple[float, ...]
    class_scores: tuple[float, ...]


@dataclass(frozen=True)
class Predictor:
    model: nn.Module
    model_id: ClassificationModel
    preprocessing: Preprocessing
    device: str
    checkpoint_sha256: str

    @torch.inference_mode()
    def predict(self, image: Image.Image, roi_id: str) -> Prediction:
        if not isinstance(roi_id, str) or not roi_id.strip():
            raise TrainingError("Prediction requires an object or ROI ID.")
        output = logits(self.model, self.preprocessing.tensor(image).unsqueeze(0).to(self.device))[0].float().cpu()
        return Prediction(
            roi_id, str(self.model_id), CLASSIFICATION_CLASSES, tuple(output.tolist()),
            tuple(output.softmax(dim=0).tolist()),
        )


def load_predictor(
    run: Path, *, checkpoint: Literal["best", "last"] = "best", device: str = "cpu",
    expected_sha256: str | None = None,
) -> Predictor:
    """Load from a trusted completed run, optionally pinning an independent SHA-256."""
    metadata = read_run(run)
    if metadata.get("status") != "completed" or checkpoint not in ("best", "last"):
        raise TrainingError("Prediction requires a completed classification run and a best or last checkpoint.")
    try:
        contract = metadata["contract"]
        record = metadata["checkpoints"][checkpoint]
        fingerprint = metadata["contract_fingerprint"]
        name = ClassificationModel(contract["model"]["id"])
        backend = backend_for(name)
        libraries = backend.versions()
        if (
            digest_json(contract) != fingerprint or contract["class_order"] != list(CLASSIFICATION_CLASSES)
            or contract["model"] != model_record(name, backend, libraries)
            or contract["runtime"]["libraries"] != libraries
        ):
            raise ValueError
        if expected_sha256 is not None and record["sha256"] != expected_sha256:
            raise TrainingError("The classification checkpoint does not match the supplied SHA-256 pin.")
        config = ClassificationConfig.model_validate_json(
            json.dumps({**contract["profile"], "initialization": "scratch"}),
        )
        resolved = resolve_torch_device(torch, device, backend.devices)
        classifier, preprocessing = backend.load().build(backend, config)
        if contract["preprocessing"] != preprocessing.record():
            raise ValueError
        payload = load_verified(run, record, backend.checkpoint_format, fingerprint)
        classifier.model.load_state_dict(payload["model"], strict=True)
        return Predictor(classifier.model.to(resolved).eval(), name, preprocessing, resolved, record["sha256"])
    except (KeyError, TypeError, ValueError, RuntimeError):
        raise TrainingError("Classification model, preprocessing or backend is incompatible with this run.") from None
