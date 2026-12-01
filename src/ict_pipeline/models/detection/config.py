"""Training profile shared with the verified detection predictor."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...data.prepared_dataset import DEFECT_CLASSES, REGION_CLASSES, DetectionMode
from ..contracts import CheckpointConfig, TrainingError
from ..registry import REGISTRY, DetectionBackend, DetectionModel


class DetectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    task: DetectionMode = "inspection_region"
    scale: str | None = None
    image_size: int = Field(default=640, ge=64)
    epochs: int = Field(default=1, ge=1)
    lr: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    weight_decay: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    optimizer: Literal["SGD", "AdamW"] | None = None
    scheduler: Literal["constant", "cosine"] | None = None
    warmup_epochs: int = Field(default=0, ge=0)
    early_stopping_patience: int | None = Field(default=None, ge=1)
    select_by: Literal["map50_95", "localization_recall"] = "map50_95"
    confidence: float = Field(default=0.25, ge=0.001, le=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    train_limit: int | None = Field(default=None, ge=1)
    validation_limit: int | None = Field(default=None, ge=1)
    checkpoint_policy: Literal["best_last", "all_epochs"] = "best_last"
    checkpoint: CheckpointConfig | None = None

    @property
    def classes(self) -> tuple[str, ...]:
        return REGION_CLASSES if self.task == "inspection_region" else DEFECT_CLASSES

    def resolved(self, name: DetectionModel) -> "DetectionConfig":
        backend = backend_for(name)
        scale = self.scale or backend.scales[0]
        if scale not in backend.scales:
            raise TrainingError(f"Select a scale from {', '.join(backend.scales)} for {name}.")
        if self.warmup_epochs >= self.epochs:
            raise TrainingError("warmup_epochs must be below the planned epoch count.")
        if name == DetectionModel.YOLO and (self.image_size < 64 or self.image_size % 32):
            raise TrainingError("YOLO26 image_size must be a multiple of 32.")
        if name == DetectionModel.RF_DETR and self.optimizer not in (None, "AdamW"):
            raise TrainingError("This RF-DETR profile uses the official AdamW optimizer.")
        if self.checkpoint and self.checkpoint.trusted_pickle and name != DetectionModel.YOLO:
            raise TrainingError("Native Ultralytics pickle is supported only by YOLO26.")
        if self.checkpoint and name == DetectionModel.RF_DETR and scale not in ("Small", "Medium", "Large"):
            raise TrainingError("Pinned RF-DETR COCO initialization supports Small, Medium and Large.")
        return self.model_copy(update={"scale": scale})

    def limits(self, stage: str) -> tuple[int | None, int | None]:
        if stage == "smoke":
            return self.train_limit or 8, self.validation_limit or 8
        if stage in ("overfit", "pilot") and self.train_limit is None:
            raise TrainingError(f"{stage} requires an explicit detection train_limit.")
        if stage == "full" and (self.train_limit is not None or self.validation_limit is not None):
            raise TrainingError("Full detection training requires the complete eligible Train and Validation roles.")
        return self.train_limit, self.validation_limit


def backend_for(name: DetectionModel) -> DetectionBackend:
    backend = REGISTRY[name]
    assert isinstance(backend, DetectionBackend)
    return backend


def read_profile(path: Path) -> DetectionConfig:
    try:
        return DetectionConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    except ValidationError as exc:
        details = ", ".join(
            ".".join(map(str, error["loc"])) or error["msg"]
            for error in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise TrainingError(f"Invalid detection profile. {details}") from None
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        raise TrainingError("Cannot read the detection YAML profile.") from None
