"""Turn PreparedDataset ROI references into tensors at the loader boundary."""

import stat
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import Tensor
from torchvision.transforms.functional import pil_to_tensor

from ...data.model import DataError
from ...data.prepared_dataset import CLASSIFICATION_CLASSES, ClassificationSample, PreparedDataset, ResearchSplit
from ...workspace import is_link
from ..contracts import TrainingError


@dataclass(frozen=True)
class Preprocessing:
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str
    official_size: tuple[int, int]
    official_crop_pct: float | None
    official_resize_size: tuple[int, ...] | None = None
    official_crop_mode: str | None = None

    def record(self) -> dict:
        return {
            "contract": "rgb-letterbox-v1",
            "image_size": self.image_size, "mean": list(self.mean), "std": list(self.std),
            "interpolation": self.interpolation, "padding": "centered RGB nearest normalization mean",
            "official_reference": {
                "crop_size": list(self.official_size), "crop_pct": self.official_crop_pct,
                "resize_size": list(self.official_resize_size) if self.official_resize_size else None,
                "crop_mode": self.official_crop_mode,
            },
        }

    def tensor(self, image: Image.Image, *, horizontal_flip: float = 0.0) -> Tensor:
        if image.mode != "RGB" or min(image.size) < 1:
            raise TrainingError("Expected a non-empty RGB object crop.")
        if horizontal_flip and torch.rand(()).item() < horizontal_flip:
            image = ImageOps.mirror(image)
        scale = self.image_size / max(image.size)
        width, height = (max(1, round(side * scale)) for side in image.size)
        image = image.resize((width, height), Image.Resampling[self.interpolation.upper()])
        canvas = Image.new("RGB", (self.image_size, self.image_size), tuple(round(value * 255) for value in self.mean))
        canvas.paste(image, ((self.image_size - width) // 2, (self.image_size - height) // 2))
        mean = torch.tensor(self.mean).reshape(3, 1, 1)
        std = torch.tensor(self.std).reshape(3, 1, 1)
        return pil_to_tensor(canvas).to(torch.float32).div_(255).sub_(mean).div_(std)


def load_views(dataset: PreparedDataset) -> tuple[tuple[ClassificationSample, ...], tuple[ClassificationSample, ...]]:
    train = tuple(dataset.classification_view("train"))
    validation = tuple(dataset.classification_view("validation"))
    if not train or not validation:
        raise DataError("Classification requires non-empty Train and Validation roles.")
    for role, rows in (("train", train), ("validation", validation)):
        if any(
            row.source.draft_split != role or row.source.disposition != "target"
            or not 0 <= row.class_index < len(CLASSIFICATION_CLASSES)
            for row in rows
        ):
            raise DataError("Incompatible classification role or target contract.")
    if ({row.source.image_id for row in train} & {row.source.image_id for row in validation}
            or {row.source.group_id for row in train} & {row.source.group_id for row in validation}):
        raise DataError("A source image or group crosses classification Train and Validation.")
    return train, validation


def read_crop(path: Path, size: tuple[int, int]) -> Image.Image:
    try:
        info = path.lstat()
        if is_link(info) or not stat.S_ISREG(info.st_mode):
            raise ValueError
        with path.open("rb") as stream:
            with Image.open(stream) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != size or image.n_frames != 1:
                    raise ValueError
                image.verify()
            stream.seek(0)
            with Image.open(stream) as image:
                image.load()
                return image.copy()
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError, EOFError, struct.error):
        raise TrainingError(
            "A classification crop is missing, damaged, or disagrees with the prepared RGB PNG geometry."
        ) from None


class CropDataset:
    def __init__(
        self, samples: tuple[ClassificationSample, ...], identity: str, role: ResearchSplit,
        preprocessing: Preprocessing, horizontal_flip: float = 0.0,
    ):
        self.samples = samples
        self.identity = identity
        self.preprocessing = preprocessing
        self.horizontal_flip = horizontal_flip if role == "train" else 0.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        source = sample.source
        assert source.crop_xyxy is not None
        left, top, right, bottom = source.crop_xyxy
        image = read_crop(sample.crop, (right - left, bottom - top))
        return {
            "image": self.preprocessing.tensor(image, horizontal_flip=self.horizontal_flip),
            "target": sample.class_index, "object_id": source.object_id, "image_id": source.image_id,
            "group_id": source.group_id, "role": source.draft_split, "source_category": source.source_category,
            "source_category_name": source.source_category_name,
            "binary_target": source.binary_target, "family_target": source.family_target,
            "source_id": source.source_id, "source_version": source.source_version,
            "provider_split": source.provider_split, "dataset_identity": self.identity,
        }
