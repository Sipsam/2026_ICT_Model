"""Verified ROI anomaly prediction and research-only object metrics."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from ...pipeline.store import RunStore
from ...workspace import Workspace, digest_json, validate_run_id
from ..checkpoint import load_verified
from ..contracts import TrainingError
from ..registry import AnomalyModel, resolve_torch_device
from .adapter import isolated_seed
from .config import AnomalyConfig, backend_for, encoder_id
from .data import VALIDATION


@dataclass(frozen=True)
class ROITransform:
    """Scale continuous pixel-edge coordinates between the crop and input grid."""

    original_size: tuple[int, int]
    input_size: tuple[int, int]
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def scale_xy(self) -> tuple[float, float]:
        return tuple(target / source for source, target in zip(self.original_size, self.input_size, strict=True))

    def to_input(self, x: float, y: float) -> tuple[float, float]:
        sx, sy = self.scale_xy
        return x * sx, y * sy

    def to_original(self, x: float, y: float) -> tuple[float, float]:
        sx, sy = self.scale_xy
        return x / sx, y / sy


@dataclass(frozen=True)
class Prediction:
    roi_id: str
    model_id: AnomalyModel
    raw_score: float
    raw_map: torch.Tensor
    transform: ROITransform

    @property
    def map_size(self) -> tuple[int, int]:
        return self.raw_map.shape[-1], self.raw_map.shape[-2]

    def map_in_original_roi(self) -> torch.Tensor:
        width, height = self.transform.original_size
        return torch.nn.functional.interpolate(
            self.raw_map[None, None], size=(height, width), mode="bilinear", align_corners=False,
        )[0, 0]


class Predictor:
    def __init__(self, model_id, adapter, module, preprocessing, device):
        self.model_id = model_id
        self.adapter = adapter
        self.module = module.eval()
        self.preprocessing = preprocessing
        self.device = device

    @torch.inference_mode()
    def batch(self, images):
        output = self.adapter.predict(self.module, images.to(self.device))
        scores = output.pred_score.detach().float().cpu().reshape(-1)
        maps = output.anomaly_map.detach().float().cpu()
        if maps.ndim == 4 and maps.shape[1] == 1:
            maps = maps[:, 0]
        if (len(scores) != len(images) or maps.ndim != 3 or len(maps) != len(images)
                or min(maps.shape[-2:]) < 1 or not torch.isfinite(scores).all() or not torch.isfinite(maps).all()):
            raise TrainingError("Anomalib returned invalid raw scores or maps.")
        return scores, maps

    def predict(self, roi: Image.Image, roi_id: str) -> Prediction:
        if not isinstance(roi_id, str) or not roi_id.strip():
            raise TrainingError("A non-empty ROI ID is required.")
        tensor = self.preprocessing.tensor(roi)
        scores, maps = self.batch(tensor[None])
        size = self.preprocessing.size
        return Prediction(roi_id, self.model_id, scores[0].item(), maps[0], ROITransform(roi.size, (size, size)))


def validate(predictor: Predictor, loader, budget) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = {key: [] for key in VALIDATION}
    conditions = {key: [] for key in VALIDATION}
    for batch in loader:
        budget()
        values, _ = predictor.batch(batch["image"])
        for cohort, condition, score in zip(batch["cohort"], batch["condition"], values.tolist(), strict=True):
            scores[cohort].append(score)
            conditions[cohort].append(int(condition == "defect"))

    def compare(keys):
        labels = [label for key in keys for label in conditions[key]]
        values = [value for key in keys for value in scores[key]]
        normal, defect = labels.count(0), labels.count(1)
        result = {"normal": normal, "defect": defect, "auroc": None, "aupr": None}
        if normal and defect:
            result.update(auroc=float(roc_auc_score(labels, values)), aupr=float(average_precision_score(labels, values)))
        else:
            result["undefined"] = "requires both normal and defect samples"
        return result

    distributions = {}
    for key, values in scores.items():
        summary = {"count": len(values)}
        if values:
            minimum, q05, median, q95, maximum = torch.quantile(
                torch.tensor(values, dtype=torch.float64), torch.tensor([0, 0.05, 0.5, 0.95, 1], dtype=torch.float64),
            ).tolist()
            summary.update(min=minimum, p05=q05, median=median, p95=q95, max=maximum)
        distributions[key] = summary
    return {
        "cohorts": distributions, "research_pooled": compare(VALIDATION[:3]),
        "known_vs_normal": compare(VALIDATION[:2]), "other_vs_normal": compare((VALIDATION[0], VALIDATION[2])),
        "aupr_method": "average precision", "threshold": None,
    }


def read_run(run: Path, *, for_resume: bool = False) -> dict:
    try:
        validate_run_id(run.name)
        with RunStore(run.parent, run.name).inspect() as active:
            if active:
                raise TrainingError("The source anomaly run is active.")
            metadata = json.loads(Workspace(run).path("run.json").read_bytes())
        contract = metadata["contract"]
        model = AnomalyModel(contract["model"]["id"])
        statuses = ("running", "interrupted") if for_resume else ("completed", "interrupted")
        if (metadata["schema_version"] != 1 or metadata["run_id"] != run.name or metadata["model"] != contract["model"]
                or digest_json(contract) != metadata["contract_fingerprint"]
                or metadata["checkpoint_format"] != backend_for(model).checkpoint_format
                or metadata["status"] not in statuses
                or set(metadata["checkpoints"]) != {"last"}):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError):
        raise TrainingError("Invalid or incompatible anomaly run metadata.") from None
    return metadata


def load_predictor(run: Path, *, expected_sha256: str | None = None, device: str = "cpu") -> Predictor:
    metadata = read_run(run)
    contract = metadata["contract"]
    model = AnomalyModel(contract["model"]["id"])
    backend = backend_for(model)
    try:
        if backend.versions() != contract["model"]["libraries"]:
            raise TrainingError("Anomaly artifact libraries differ from the verified run.")
        config = AnomalyConfig.model_validate(contract["profile"]).resolved(model)
        encoder = encoder_id(model, config)
        record = metadata["checkpoints"]["last"]
        if expected_sha256 is not None and record["sha256"] != expected_sha256:
            raise TrainingError("Anomaly artifact differs from the supplied SHA-256 pin.")
        payload = load_verified(run, record, backend.checkpoint_format, metadata["contract_fingerprint"],
                                artifact_kind="Anomaly")
        actual_device = resolve_torch_device(torch, device, backend.devices)
        with isolated_seed(config.seed, actual_device):
            adapter = backend.load()
            preprocessing = adapter.preprocessing(config)
            if (encoder != contract["model"]["encoder"] or preprocessing.record() != contract["preprocessing"]
                    or backend.architecture != contract["model"]["architecture"]
                    or adapter.settings(config) != contract["model_settings"]):
                raise TrainingError("Anomaly artifact model or input contract is incompatible.")
            module = adapter.build(config, encoder, saved=payload["model"]).to(actual_device)
        return Predictor(model, adapter, module, preprocessing, actual_device)
    except (OSError, KeyError, TypeError, RuntimeError, ValueError):
        raise TrainingError("Cannot reconstruct the verified anomaly model.") from None
