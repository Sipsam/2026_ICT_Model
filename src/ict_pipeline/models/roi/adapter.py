"""Offline builders for the three registered ROI classification backends."""

import pickle
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch import Tensor, nn

from ...config.settings import Credentials, is_filesystem_path
from ...data.prepared_dataset import CLASSIFICATION_CLASSES
from ...training_storage import guard_training_write
from ..contracts import CheckpointConfig, TrainingError
from ..registry import ClassificationBackend
from ..weights import VerifiedWeights, _verified_copy
from .config import ClassificationConfig
from .data import Preprocessing


@dataclass(frozen=True)
class Classifier:
    model: nn.Module
    head: nn.Module
    train_modules: tuple[nn.Module, ...]
    full: bool
    source_tensor_count: int | None = None

    def train_mode(self) -> None:
        self.model.train(self.full)
        for module in self.train_modules:
            module.train()

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


def logits(model: nn.Module, images: Tensor) -> Tensor:
    result = model(images)
    if not isinstance(result, Tensor) or result.shape != (len(images), len(CLASSIFICATION_CLASSES)):
        raise TrainingError("Classifier output must have shape [batch, 6].")
    if not torch.isfinite(result).all():
        raise TrainingError("Classifier produced non-finite logits.")
    return result


def resolve_initialization(
    backend: ClassificationBackend, spec: CheckpointConfig, directory: Path,
    libraries: dict[str, str], credentials: Credentials,
) -> VerifiedWeights:
    if (spec.architecture != backend.architecture or spec.library_version != libraries[backend.library]
            or spec.license != backend.weight_license or spec.format not in ("state_dict", "safetensors")):
        raise TrainingError("Pinned initialization must match the registered architecture, backend version and weight license.")
    credentials.protect_path(spec.source, "Classification weight source")
    credentials.protect_path(spec.origin, "Classification weight origin")
    credentials.protect_path(spec.revision, "Classification weight revision")
    origin = urlsplit(spec.origin)
    if "://" in spec.origin and (origin.scheme != "https" or not origin.hostname or origin.username is not None):
        raise TrainingError("Use a provider identifier or public HTTPS origin without credentials.")
    if not is_filesystem_path(spec.source):
        raise TrainingError("Use a local pretrained tensor file.")
    path = Path(spec.source)
    if path.drive and not path.is_absolute():
        raise TrainingError("Use a local checkpoint path independent of the current drive directory.")
    path = (directory / path).resolve()
    credentials.protect_path(str(path), "Resolved classification weight path")
    source_classes = 0 if backend.adapter == "DINOv3" else 1000
    if spec.source_classes is not None and spec.source_classes != source_classes:
        raise TrainingError("Use the registered encoder or ImageNet-1K tensor layout.")
    return VerifiedWeights(path, spec, source_classes)


class ClassificationAdapter:
    min_size = 32
    patch_size: int | None = None

    def validate(self, config: ClassificationConfig) -> None:
        if config.image_size < self.min_size or (self.patch_size and config.image_size % self.patch_size):
            raise TrainingError("Input resolution is incompatible with the classifier minimum size or patch size.")
        if config.strategy == "partial" and self.patch_size is None:
            raise TrainingError("Explicit partial block tuning is supported for DINOv3.")

    def build(
        self, backend: ClassificationBackend, config: ClassificationConfig,
        *, weights: VerifiedWeights | None = None, output: Path | None = None,
    ) -> tuple[Classifier, Preprocessing]:
        self.validate(config)
        model, preprocessing = self.create(backend, config.image_size)
        blocks = self.blocks(model, config)
        source_tensor_count = None
        if weights is not None:
            assert output is not None
            if not weights.path.is_file():
                raise TrainingError("The pinned pretrained checkpoint is missing from the local cache.")
            guard_training_write(output, weights.path.stat().st_size)
            with _verified_copy(weights, output) as path:
                try:
                    if weights.spec.format == "safetensors":
                        from safetensors.torch import load_file

                        state = load_file(path, device="cpu")
                    else:
                        state = torch.load(path, map_location="cpu", weights_only=True)
                    reference = model.state_dict()
                    if not isinstance(state, dict) or state.keys() != reference.keys() or any(
                        not isinstance(value, Tensor) or value.shape != reference[key].shape
                        or value.dtype != reference[key].dtype or value.layout != torch.strided
                        or not torch.isfinite(value).all()
                        for key, value in state.items()
                    ):
                        raise ValueError
                    model.load_state_dict(state, strict=True)
                    source_tensor_count = len(state)
                except (ValueError, RuntimeError, OSError, EOFError, TypeError, pickle.UnpicklingError):
                    raise TrainingError("Pretrained tensors must match the registered backend's flat state dictionary.") from None
        head = self.replace_head(model)
        modules = (head, *blocks)
        full = config.strategy == "full"
        model.requires_grad_(full)
        for module in modules:
            module.requires_grad_(True)
        return Classifier(model, head, modules, full, source_tensor_count), preprocessing

    def blocks(self, model: nn.Module, config: ClassificationConfig) -> tuple[nn.Module, ...]:
        return ()


class TimmClassifier(ClassificationAdapter):
    def create(self, backend: ClassificationBackend, size: int) -> tuple[nn.Module, Preprocessing]:
        import timm

        options = {"img_size": size, "global_pool": "token"} if self.patch_size else {}
        model = timm.create_model(backend.architecture, pretrained=False, **options)
        official = model.pretrained_cfg
        return model, Preprocessing(
            size, official["mean"], official["std"], official["interpolation"],
            official["input_size"][1:], official["crop_pct"], official_crop_mode=official["crop_mode"],
        )

    def replace_head(self, model: nn.Module) -> nn.Module:
        model.reset_classifier(len(CLASSIFICATION_CLASSES))
        return model.get_classifier()


class DINOv3(TimmClassifier):
    patch_size = 16

    def blocks(self, model: nn.Module, config: ClassificationConfig) -> tuple[nn.Module, ...]:
        if model.patch_embed.patch_size != (self.patch_size, self.patch_size):
            raise TrainingError("Installed DINOv3 patch embedding differs from the registry contract.")
        if any(index >= len(model.blocks) for index in config.train_blocks):
            raise TrainingError(f"Select actual DINOv3 block indices between 0 and {len(model.blocks) - 1}.")
        return tuple(model.blocks[index] for index in config.train_blocks)


class EfficientNetV2(ClassificationAdapter):
    def create(self, backend: ClassificationBackend, size: int) -> tuple[nn.Module, Preprocessing]:
        from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

        model = efficientnet_v2_s(weights=None)
        official = EfficientNet_V2_S_Weights.IMAGENET1K_V1.transforms()
        return model, Preprocessing(
            size, tuple(official.mean), tuple(official.std), official.interpolation.value,
            (official.crop_size[0],) * 2, None, tuple(official.resize_size), "center",
        )

    def replace_head(self, model: nn.Module) -> nn.Module:
        head = nn.Linear(model.classifier[-1].in_features, len(CLASSIFICATION_CLASSES))
        model.classifier[-1] = head
        return head
