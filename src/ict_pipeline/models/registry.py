"""Backend discovery and device selection without eager ML imports."""

from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

from .contracts import DataFormat, ModelName, TrainConfig, TrainingError

if TYPE_CHECKING:
    from .roi.adapter import ClassificationAdapter


class ClassificationModel(StrEnum):
    DINOV3 = "dinov3_vits16"
    DINOV3_BASE = "dinov3_vitb16"
    DINOV3_LARGE = "dinov3_vitl16"
    CONVNEXT = "convnextv2_tiny"
    CONVNEXT_BASE = "convnextv2_base"
    EFFICIENTNET = "efficientnetv2_s"
    EFFICIENTNET_MEDIUM = "efficientnetv2_m"


class DetectionModel(StrEnum):
    FASTER_RCNN = "fasterrcnn_resnet50_fpn_v2"
    YOLO = "yolo26"
    RF_DETR = "rf_detr"


class AnomalyModel(StrEnum):
    PATCHCORE = "patchcore"
    EFFICIENTAD = "efficientad"
    DINOMALY = "dinomaly"


Adapter = TypeVar("Adapter", covariant=True)


@dataclass(frozen=True)
class Backend(Generic[Adapter]):
    module: str
    adapter: str
    data_format: DataFormat | Literal["classification_view", "detection_view", "yolo_view", "coco_view", "anomaly_view"]
    extra: str
    libraries: tuple[str, ...]
    license: str
    checkpoint_format: str
    best_criterion: str
    devices: tuple[str, ...]
    supports_resume: bool = True

    def versions(self) -> dict[str, str]:
        try:
            versions = {name: version(name) for name in self.libraries}
        except PackageNotFoundError:
            raise TrainingError(f"Missing training dependencies. Install ict-pipeline[{self.extra}] in this environment.") from None
        if self.data_format == "yolo" and versions["ultralytics"] != "8.3.228":
            raise TrainingError("Offline YOLO training requires Ultralytics 8.3.228. Use ict-pipeline[train-yolo].")
        if self.extra == "train-rt-detr" and versions["transformers"] != "4.57.6":
            raise TrainingError("RT-DETR requires Transformers 4.57.6. Use ict-pipeline[train-rt-detr].")
        return versions

    def load(self) -> Adapter:
        return getattr(import_module(f".{self.module}", __package__), self.adapter)()


@dataclass(frozen=True, kw_only=True)
class ClassificationBackend(Backend["ClassificationAdapter"]):
    family: str
    architecture: str
    scale: str
    library: str
    weight_id: str
    weight_license: str
    weight_deployment: str


@dataclass(frozen=True, kw_only=True)
class DetectionBackend(Backend):
    family: str
    architecture: str
    scales: tuple[str, ...]
    library: str
    weight_id: str
    pinned_version: str

    def weight_for_scale(self, scale: str) -> str:
        if self.library == "rfdetr" and scale == "Large":
            return "rf-detr-large-2026.pth"
        return self.weight_id.format(scale=scale.lower())

    def versions(self) -> dict[str, str]:
        versions = super().versions()
        if versions[self.library].split("+")[0] != self.pinned_version:
            raise TrainingError(f"{self.architecture} requires {self.library} {self.pinned_version}.")
        return versions


@dataclass(frozen=True, kw_only=True)
class AnomalyBackend(Backend):
    family: str = "anomaly"
    architecture: str
    encoder: str
    fit_contract: str
    library: str = "anomalib"

    def versions(self) -> dict[str, str]:
        versions = super().versions()
        if versions["anomalib"] != "2.6.2" or versions["timm"] != "1.0.26":
            raise TrainingError("Anomaly adapters require Anomalib 2.6.2 and timm 1.0.26.")
        return versions


def _anomaly(adapter: str, architecture: str, encoder: str, fit: str, resume: bool = False) -> AnomalyBackend:
    return AnomalyBackend(
        "anomaly.adapter", adapter, "anomaly_view", "train-anomaly",
        ("anomalib", "torch", "torchvision", "timm", "lightning", "scikit-learn", "Pillow"),
        "Apache-2.0", "ict-anomaly-state-v1", "last validated fit or epoch", ("cpu", "cuda"), resume,
        architecture=architecture, encoder=encoder, fit_contract=fit,
    )


def _classifier(
    adapter: str, family: str, architecture: str, scale: str, library: str,
    weight_id: str, weight_license: str, weight_deployment: str,
) -> ClassificationBackend:
    return ClassificationBackend(
        "roi.adapter", adapter, "classification_view", "train-classification",
        tuple(dict.fromkeys(("torch", "torchvision", library, "Pillow", "numpy"))),
        "Apache-2.0" if library == "timm" else "BSD-3-Clause",
        "ict-roi-classifier-state-v1", "configured Validation metric; earliest epoch on ties", ("cpu", "cuda"),
        family=family, architecture=architecture, scale=scale, library=library,
        weight_id=weight_id, weight_license=weight_license, weight_deployment=weight_deployment,
    )


REGISTRY: dict[ModelName | ClassificationModel | DetectionModel | AnomalyModel, Backend] = {
    AnomalyModel.PATCHCORE: _anomaly("PatchCore", "anomalib.models.Patchcore", "wide_resnet50_2.tv2_in1k", "memory bank fit"),
    AnomalyModel.EFFICIENTAD: _anomaly("EfficientAD", "anomalib.models.EfficientAd", "PDN teacher", "gradient training", True),
    AnomalyModel.DINOMALY: _anomaly("Dinomaly", "anomalib.models.Dinomaly", "vit_base_patch14_reg4_dinov2.lvd142m", "gradient training", True),
    ModelName.YOLO: Backend(
        "yolo", "YoloAdapter", "yolo", "train-yolo",
        ("torch", "torchvision", "ultralytics", "numpy"), "AGPL-3.0 / Ultralytics Enterprise",
        "ultralytics-pt", "Ultralytics validation fitness", ("cpu", "cuda", "rocm", "mps"),
    ),
    ModelName.FASTER_RCNN: Backend(
        "coco", "FasterRCNNAdapter", "coco", "train-faster-rcnn",
        ("torch", "torchvision", "Pillow", "numpy"), "BSD-3-Clause",
        "ict-torch-state-v1", "minimum validation loss", ("cpu", "cuda", "rocm"),
    ),
    ModelName.RT_DETR: Backend(
        "coco", "RTDETRAdapter", "coco", "train-rt-detr",
        ("torch", "torchvision", "transformers", "scipy", "Pillow", "numpy"), "Apache-2.0",
        "ict-torch-state-v1", "minimum validation loss", ("cpu", "cuda", "rocm"),
    ),
    DetectionModel.FASTER_RCNN: DetectionBackend(
        "detection.faster_rcnn", "FasterRCNN", "detection_view", "train-classification",
        ("torch", "torchvision", "Pillow", "numpy"), "BSD-3-Clause",
        "ict-detection-state-v1", "ICT Validation metric", ("cpu", "cuda"),
        family="Faster R-CNN", architecture="fasterrcnn_resnet50_fpn_v2", scales=("resnet50_fpn_v2",),
        library="torchvision", weight_id="FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1", pinned_version="0.24.1",
    ),
    DetectionModel.YOLO: DetectionBackend(
        "detection.yolo26", "YOLO26", "yolo_view", "train-yolo26",
        ("torch", "torchvision", "ultralytics", "Pillow", "numpy", "opencv-python"), "AGPL-3.0 / Ultralytics Enterprise",
        "ict-detection-state-v1", "ICT Validation metric on native EMA", ("cpu", "cuda"),
        family="YOLO", architecture="yolo26{scale}.yaml", scales=("n", "s", "m", "l", "x"),
        library="ultralytics", weight_id="yolo26{scale}.pt", pinned_version="8.4.218",
    ),
    DetectionModel.RF_DETR: DetectionBackend(
        "detection.rf_detr", "RFDETR", "coco_view", "train-rf-detr",
        ("torch", "torchvision", "rfdetr", "transformers", "pytorch-lightning", "Pillow", "numpy"),
        "Apache-2.0 (standard sizes)", "ict-detection-state-v1", "ICT Validation metric", ("cpu", "cuda"),
        family="RF-DETR", architecture="RFDETR{scale}", scales=("Nano", "Small", "Medium", "Large"),
        library="rfdetr", weight_id="rf-detr-{scale}.pth", pinned_version="1.12.1",
    ),
    ClassificationModel.DINOV3: _classifier(
        "DINOv3", "DINOv3", "vit_small_patch16_dinov3.lvd1689m", "ViT-S/16", "timm",
        "lvd1689m", "DINOv3 License", "Requires authorized acceptance and permitted downstream use",
    ),
    ClassificationModel.DINOV3_BASE: _classifier(
        "DINOv3", "DINOv3", "vit_base_patch16_dinov3.lvd1689m", "ViT-B/16", "timm",
        "lvd1689m", "DINOv3 License", "Requires authorized acceptance and permitted downstream use",
    ),
    ClassificationModel.DINOV3_LARGE: _classifier(
        "DINOv3", "DINOv3", "vit_large_patch16_dinov3.lvd1689m", "ViT-L/16", "timm",
        "lvd1689m", "DINOv3 License", "Requires authorized acceptance and permitted downstream use",
    ),
    ClassificationModel.CONVNEXT: _classifier(
        "TimmClassifier", "ConvNeXt V2", "convnextv2_tiny.fcmae_ft_in1k", "Tiny", "timm",
        "fcmae_ft_in1k", "CC BY-NC 4.0", "Noncommercial only absent separate rights",
    ),
    ClassificationModel.CONVNEXT_BASE: _classifier(
        "TimmClassifier", "ConvNeXt V2", "convnextv2_base.fcmae_ft_in1k", "Base", "timm",
        "fcmae_ft_in1k", "CC BY-NC 4.0", "Noncommercial only absent separate rights",
    ),
    ClassificationModel.EFFICIENTNET: _classifier(
        "EfficientNetV2", "EfficientNetV2", "efficientnet_v2_s", "S", "torchvision",
        "EfficientNet_V2_S_Weights.IMAGENET1K_V1", "Provider terms review required",
        "Requires separate verification of weight and training-data terms",
    ),
    ClassificationModel.EFFICIENTNET_MEDIUM: _classifier(
        "EfficientNetV2", "EfficientNetV2", "efficientnet_v2_m", "M", "torchvision",
        "EfficientNet_V2_M_Weights.IMAGENET1K_V1", "Provider terms review required",
        "Requires separate verification of weight and training-data terms",
    ),
}


# Exact registry fingerprints before addition of the anomaly entries, for LF and CRLF checkouts.
PRE_ANOMALY_REGISTRY = (
    "df7ccd159b4ccb4366e9eb1fa5ce711938607f93b40a9483632332b93115732c",
    "e7a7d83db209287b5c18b5b73196b86ddeea28ee9c66636afaf4628a9e4ca845",
)


def prepared_resume_contract(current: dict, saved: dict, training_path: str, predecessors: tuple[str, ...]) -> dict:
    # Preserve the source contract for copied checkpoints only when every
    # non-migration field, including all other code fingerprints, matches.
    for registry in PRE_ANOMALY_REGISTRY:
        for training in predecessors:
            code = {**current["code"], "models/registry.py": registry, training_path: training}
            if saved == {**current, "code": code}:
                return saved
    return current


def resolve_device(torch: ModuleType, config: TrainConfig, backend: Backend) -> str:
    return resolve_torch_device(torch, config.device, backend.devices, precision=config.precision,
                                supports_bf16=backend.data_format != "yolo")


def resolve_torch_device(
    torch: ModuleType, requested: str, devices: tuple[str, ...], *,
    precision: str = "fp32", supports_bf16: bool = True,
) -> str:
    kind, separator, index = requested.partition(":")
    if separator and (kind != "cuda" or not index.isascii() or not index.isdecimal()):
        raise TrainingError("Use an explicit CUDA device in the form cuda:N.")
    if kind != "auto" and kind not in devices:
        raise TrainingError("This adapter does not support the requested device. Use CPU or a supported GPU backend.")
    cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    gpu = "rocm" if torch.version.hip else "cuda"
    mps = torch.backends.mps.is_available()
    if requested == "auto":
        requested = gpu if cuda and gpu in devices else "cpu"
        if requested == "cpu" and mps and "mps" in devices and precision == "fp32":
            requested = "mps"
        kind = requested
    if kind in ("cuda", "rocm") and (not cuda or kind != gpu):
        raise TrainingError(f"{requested.upper()} is unavailable in this PyTorch build. Run ict doctor or use device: cpu.")
    if separator and int(index) >= torch.cuda.device_count():
        raise TrainingError("The requested CUDA device index is unavailable. Run ict doctor.")
    if requested == "mps" and not mps:
        raise TrainingError("MPS is unavailable in this PyTorch build. Run ict doctor or use device: cpu.")
    if precision != "fp32" and kind not in ("cuda", "rocm"):
        raise TrainingError("Mixed precision requires CUDA or ROCm. Set precision: fp32 for CPU or MPS.")
    if precision == "bf16":
        if not supports_bf16:
            raise TrainingError("This YOLO backend supports fp32 and fp16. Select one of those precisions.")
        if separator:
            with torch.cuda.device(requested):
                supported = torch.cuda.is_bf16_supported(including_emulation=False)
        else:
            supported = torch.cuda.is_bf16_supported(including_emulation=False)
        if not supported:
            raise TrainingError("This GPU lacks native BF16 support. Use fp32 or fp16.")
    return f"cuda:{index or '0'}" if kind in ("cuda", "rocm") else requested


def failure_message(exc: Exception, backend: Backend) -> str:
    # Inspect backend errors for classification without exposing arbitrary library text.
    message = str(exc).lower()
    if isinstance(exc, MemoryError) or "outofmemory" in type(exc).__name__.lower() or any(
        hint in message for hint in ("out of memory", "can't allocate memory", "cannot allocate memory", "defaultcpuallocator")
    ):
        return "Training ran out of memory. Reduce batch_size or image_size and start a new run."
    if isinstance(exc, (ImportError, ModuleNotFoundError)) or "torchvision::" in message or "custom c++ ops" in message:
        return f"Cannot load the training runtime. Check compatible PyTorch and TorchVision builds and ict-pipeline[{backend.extra}]."
    if any(hint in message for hint in (
        "not implemented", "not supported on", "no kernel image", "invalid device ordinal",
        "nvidia driver", "cuda driver", "hip error",
    )):
        return "A required operator is unavailable on this device. Try device: cpu and precision: fp32."
    if isinstance(exc, OSError):
        return "Training could not read or write a file. Check dataset integrity, storage, and permissions."
    return f"Training backend failed ({type(exc).__name__}). Check the dataset, configuration, and runtime with ict doctor."
