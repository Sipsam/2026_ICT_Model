"""Offline anomaly profiles. Importing this module does not load ML backends."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts import CheckpointConfig, TrainingError
from ..registry import REGISTRY, AnomalyBackend, AnomalyModel


class AuxiliaryData(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    source: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    provenance: str = Field(min_length=1)
    license: str = Field(min_length=1)


class AnomalyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    normal_cohort: Literal["verified_normal_training", "supplier_normal_research_training"] = "verified_normal_training"
    image_size: int | None = Field(default=None, ge=32)
    epochs: int | None = Field(default=None, ge=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    train_limit: int | None = Field(default=None, ge=1)
    validation_limit: int | None = Field(default=None, ge=1)
    coreset_ratio: float | None = Field(default=None, gt=0, le=1)
    coreset_shard_batches: int | None = Field(default=None, ge=1)
    neighbors: int | None = Field(default=None, ge=1)
    feature_layers: list[Literal["layer1", "layer2", "layer3", "layer4"]] | None = Field(default=None, min_length=1)
    scale: str | None = None
    checkpoint: CheckpointConfig | None = None
    auxiliary: AuxiliaryData | None = None

    def resolved(self, model: AnomalyModel) -> "AnomalyConfig":
        size = self.image_size or {AnomalyModel.PATCHCORE: 224, AnomalyModel.EFFICIENTAD: 256,
                                   AnomalyModel.DINOMALY: 252}[model]
        if self.checkpoint and (self.checkpoint.trusted_pickle or self.checkpoint.source_classes is not None):
            raise TrainingError("Anomaly initialization requires a tensor-only encoder or teacher state.")
        if model == AnomalyModel.PATCHCORE:
            if any(value is not None for value in (self.epochs, self.scale, self.auxiliary)):
                raise TrainingError("PatchCore accepts coreset_ratio and neighbors, with one memory bank fit.")
            layers = self.feature_layers or ["layer2", "layer3"]
            if layers != sorted(set(layers)):
                raise TrainingError("PatchCore feature_layers must be unique and in backbone order.")
            return self.model_copy(update={"image_size": size, "coreset_ratio": self.coreset_ratio or 0.1,
                                           "neighbors": self.neighbors or 9, "feature_layers": layers})
        if any(value is not None for value in (
            self.coreset_ratio, self.coreset_shard_batches, self.neighbors, self.feature_layers,
        )):
            raise TrainingError("Coreset settings, neighbors and feature_layers apply only to PatchCore.")
        if model == AnomalyModel.EFFICIENTAD:
            scale = self.scale or "small"
            if scale not in ("small", "medium") or size != 256:
                raise TrainingError("EfficientAD requires 256-pixel ROI inputs and scale small or medium.")
        else:
            scale = self.scale or "base"
            if scale not in ("small", "base") or size % 14 or self.auxiliary:
                raise TrainingError("Dinomaly requires small or base DINOv2 and an input size divisible by 14.")
        return self.model_copy(update={"image_size": size, "epochs": self.epochs or 1, "scale": scale})

    def limits(self, stage: str) -> tuple[int | None, int | None]:
        if stage == "smoke":
            return self.train_limit or 4, self.validation_limit or 4
        if stage == "full" and self.train_limit is None and self.validation_limit is None:
            return None, None
        if stage == "pilot" and self.train_limit is not None:
            return self.train_limit, self.validation_limit
        raise TrainingError("Anomaly supports Smoke, capped Pilot, and uncapped Full. Gradient models also support epoch Resume.")


def backend_for(model: AnomalyModel) -> AnomalyBackend:
    backend = REGISTRY[model]
    assert isinstance(backend, AnomalyBackend)
    return backend


def encoder_id(model: AnomalyModel, config: AnomalyConfig) -> str:
    if model == AnomalyModel.EFFICIENTAD:
        return f"pretrained_teacher_{config.scale}"
    if model == AnomalyModel.DINOMALY and config.scale == "small":
        return "vit_small_patch14_reg4_dinov2.lvd142m"
    return backend_for(model).encoder


def read_profile(path: Path) -> AnomalyConfig:
    try:
        return AnomalyConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, error["loc"])) or error["msg"] for error in
                           exc.errors(include_input=False, include_context=False, include_url=False))
        raise TrainingError(f"Invalid anomaly profile. {fields}") from None
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        raise TrainingError("Cannot read the anomaly YAML profile.") from None
