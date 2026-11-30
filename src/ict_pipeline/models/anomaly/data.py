"""Read native PreparedDataset anomaly cohorts without copying crops."""

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from ...data.model import DataError
from ...data.object_dataset import ObjectSample
from ...data.prepared_dataset import AnomalyCohort, PreparedDataset
from ...evaluation.development_protocol import DevelopmentProtocol
from ...workspace import digest_json
from ..contracts import TrainingError
if TYPE_CHECKING:
    from torch import Tensor

VALIDATION = (
    "normal_research_validation", "known_defect_evaluation", "other_defect_evaluation",
    "unseen_defect_evaluation", "out_of_domain_evaluation",
)


@dataclass(frozen=True)
class Sample:
    source: ObjectSample
    crop: Path
    cohort: AnomalyCohort

    def read(self) -> Image.Image:
        from ..roi.data import read_crop

        assert self.source.crop_xyxy is not None
        x0, y0, x1, y1 = self.source.crop_xyxy
        try:
            return read_crop(self.crop, (x1 - x0, y1 - y0))
        except TrainingError as exc:
            raise TrainingError("An anomaly crop is missing, damaged, or disagrees with the prepared RGB PNG geometry.") from exc


def _samples(dataset: PreparedDataset, cohort: AnomalyCohort, role: str, condition: str | None) -> tuple[Sample, ...]:
    result = []
    for source, crop in dataset.anomaly_view(cohort):
        if (crop is None or source.crop_xyxy is None or source.disposition not in ("target", "ignored")
                or source.reason not in (None, "outside_target_families")
                or source.draft_split != role or source.object_state not in ("normal", "defect")
                or (condition is not None and source.object_state != condition)):
            raise DataError(f"PreparedDataset row disagrees with the {cohort} contract.")
        result.append(Sample(source, crop, cohort))
    return tuple(result)


def conflicting_normals(dataset: PreparedDataset, image_ids: set[str]) -> set[str]:
    conflicts = set()
    for image_id in image_ids:
        for left, right, _ in dataset.overlapping_annotations(image_id):
            if {left.object_state, right.object_state} == {"normal", "defect"}:
                conflicts.add(left.object_id if left.object_state == "normal" else right.object_id)
    return conflicts


def select_cohorts(dataset: PreparedDataset, normal_cohort: AnomalyCohort, limits: tuple[int | None, int | None],
                   protocol: DevelopmentProtocol | None = None):
    if normal_cohort not in ("verified_normal_training", "supplier_normal_research_training"):
        raise DataError("Select a normal training cohort.")
    normal = _samples(dataset, normal_cohort, "train", "normal")
    validation = {cohort: _samples(dataset, cohort, "validation",
                                   "normal" if cohort == VALIDATION[0] else "defect" if cohort != VALIDATION[-1] else None)
                  for cohort in VALIDATION}
    if protocol:
        validation = {key: tuple(item for item in rows if protocol.selects(item.source))
                      for key, rows in validation.items()}
    val = tuple(chain.from_iterable(validation.values()))
    for field in ("image_id", "group_id"):
        if {getattr(s.source, field) for s in normal} & {getattr(s.source, field) for s in val}:
            raise DataError("A source image or group crosses anomaly Train and Validation.")
    conflicts = conflicting_normals(dataset, {sample.source.image_id for sample in normal})
    eligible = tuple(sample for sample in normal if sample.source.object_id not in conflicts)
    train = eligible[:limits[0]]
    if not train:
        raise DataError(f"No eligible normal training crops in {normal_cohort}.")
    if not val:
        role = "Selection" if protocol else "Validation"
        raise DataError(f"Anomaly requires a non-empty {role} population.")
    selected = {key: rows[:limits[1]] for key, rows in validation.items()}

    def record(rows, available):
        return {"available": available, "selected": len(rows),
                "fingerprint": digest_json([s.source.object_id for s in rows])}

    return train, tuple(chain.from_iterable(selected.values())), {
        normal_cohort: {**record(train, len(normal)), "eligible": len(eligible),
                        "conflicting_normal_excluded": len(normal) - len(eligible)},
        **{key: record(rows, len(validation[key])) for key, rows in selected.items()},
    }


@dataclass(frozen=True)
class Preprocessing:
    size: int
    imagenet: bool

    def record(self) -> dict:
        return {"input_size": [self.size, self.size], "color": "RGB", "resize": "bilinear direct",
                "padding": [0, 0, 0, 0], "normalization": "ImageNet" if self.imagenet else "backend internal",
                "augmentation": "none for PreparedDataset crops"}

    def tensor(self, image: Image.Image) -> "Tensor":
        from torchvision.transforms import functional as F

        if image.mode != "RGB" or min(image.size) < 1:
            raise TrainingError("Expected a non-empty RGB object crop.")
        tensor = F.pil_to_tensor(image.resize((self.size, self.size), Image.Resampling.BILINEAR)).float().div_(255)
        if self.imagenet:
            tensor = F.normalize(tensor, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        return tensor


class CropDataset:
    def __init__(self, rows: tuple[Sample, ...], identity: str, preprocessing: Preprocessing):
        self.rows = rows
        self.identity = identity
        self.preprocessing = preprocessing

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        sample = self.rows[index]
        row = sample.source
        image = sample.read()
        return {
            "image": self.preprocessing.tensor(image), "width": image.width, "height": image.height,
            "object_id": row.object_id, "image_id": row.image_id, "group_id": row.group_id,
            "research_role": row.draft_split, "provider_split": row.provider_split,
            "source_category": row.source_category, "condition": row.object_state,
            "dataset_identity": self.identity, "cohort": sample.cohort,
        }
