"""Classification profiles shared by the CLI, training and checkpoint reader."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..contracts import CheckpointConfig, TrainingError

Stage = Literal["smoke", "overfit", "pilot", "full", "resume"]
Strategy = Literal["frozen", "partial", "full"]


class ClassificationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    image_size: int = Field(default=224, ge=32)
    strategy: Strategy = "frozen"
    train_blocks: tuple[int, ...] = ()
    epochs: int = Field(default=1, ge=1)
    lr: float = Field(default=0.001, gt=0, allow_inf_nan=False)
    backbone_lr: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    weight_decay: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    optimizer: Literal["AdamW", "Adam", "SGD"] = "AdamW"
    scheduler: Literal["cosine", "constant"] = "cosine"
    warmup_epochs: int = Field(default=0, ge=0)
    early_stopping_patience: int | None = Field(default=None, ge=1)
    select_by: Literal["macro_f1", "accuracy", "loss"] = "macro_f1"
    class_weight: Literal["none", "inverse_frequency"] = "none"
    horizontal_flip: float = Field(default=0.0, ge=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    train_limit: int | None = Field(default=None, ge=1)
    checkpoint_policy: Literal["best_last", "all_epochs"] = "best_last"
    initialization: Literal["scratch", "pretrained"] = "scratch"
    checkpoint: CheckpointConfig | None = None

    @model_validator(mode="after")
    def validate_training(self) -> Self:
        if (self.strategy == "partial") != bool(self.train_blocks):
            raise ValueError("Only partial fine-tuning requires explicit train_blocks.")
        if len(set(self.train_blocks)) != len(self.train_blocks) or any(i < 0 for i in self.train_blocks):
            raise ValueError("train_blocks must contain unique zero-based block indices.")
        if self.backbone_lr is not None and self.strategy == "frozen":
            raise ValueError("backbone_lr requires a trainable backbone.")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be below the planned epoch count.")
        if (self.initialization == "pretrained") != (self.checkpoint is not None):
            raise ValueError("Pretrained initialization requires one local pinned checkpoint.")
        if self.checkpoint and self.checkpoint.trusted_pickle:
            raise ValueError("Use a tensor-only state_dict or safetensors checkpoint.")
        return self

    def train_cap(self, stage: Stage) -> int | None:
        if stage == "smoke":
            return self.train_limit or 12
        if stage in ("overfit", "pilot") and self.train_limit is None:
            raise TrainingError(f"{stage} requires an explicit train_limit in the classification profile.")
        if stage == "full" and self.train_limit is not None:
            raise TrainingError("Full classification training uses the complete Train role.")
        return self.train_limit


def read_profile(path: Path) -> ClassificationConfig:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if isinstance(values, dict) and isinstance(values.get("train_blocks"), list):
            values["train_blocks"] = tuple(values["train_blocks"])
        return ClassificationConfig.model_validate(values)
    except ValidationError as exc:
        details = ", ".join(
            ".".join(map(str, error["loc"])) or error["msg"]
            for error in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise TrainingError(f"Invalid classification profile. {details}") from None
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        raise TrainingError("Cannot read the classification YAML profile.") from None
