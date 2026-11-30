"""Prepare role-preserving backend targets from the shared Detection View."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from os.path import relpath
from pathlib import Path

from PIL import Image

from ...data.model import Box
from ...data.prepared_dataset import DetectionImage, DetectionMode, PreparedDataset
from ...evaluation.development_protocol import DevelopmentProtocol
from ...workspace import Workspace, atomic_write_json, digest_json
from ..contracts import TrainingError

DATA_CONTRACT = 1


@dataclass(frozen=True)
class Cohort:
    train: tuple[DetectionImage, ...]
    validation: tuple[DetectionImage, ...]

    def record(self) -> dict:
        result = {}
        for role, rows in (("train", self.train), ("validation", self.validation)):
            sources = [row.targets[0].source for row in rows]
            result[role] = {
                "images": len(rows), "objects": sum(len(row.targets) for row in rows),
                "supplier_roles": dict(Counter(source.provider_split for source in sources)),
                "class_counts": dict(Counter(str(target.category_index) for row in rows for target in row.targets)),
                "fingerprint": digest_json([
                    [row.image_id, source.group_id, role, source.provider_split,
                     [target.source.object_id for target in row.targets]]
                    for row, source in zip(rows, sources, strict=True)
                ]),
            }
        return result


def select_cohort(dataset: PreparedDataset, mode: DetectionMode, limits: tuple[int | None, int | None],
                  protocol: DevelopmentProtocol | None = None) -> Cohort:
    train_view = dataset.detection_view("train", mode)
    selection_view = (dataset.detection_view("validation", mode, include_source=protocol.selects)
                      if protocol else dataset.detection_view("validation", mode))
    train, validation = (
        tuple(islice((row for row in view if not row.pending), limit))
        for view, limit in zip((train_view, selection_view), limits, strict=True)
    )
    if not train or not validation:
        validation_role = "Selection" if protocol else "Validation"
        raise TrainingError(f"Detection requires eligible annotated images in both Train and {validation_role}.")
    groups = set()
    ids = set()
    for index, rows in enumerate((train, validation)):
        for row in rows:
            source = row.targets[0].source
            if source.draft_split != ("train", "validation")[index]:
                raise TrainingError("Detection view contains a source outside its assigned role.")
            if row.image_id in ids or (index and source.group_id in groups):
                raise TrainingError("Detection Train and Validation overlap by source image or group.")
            ids.add(row.image_id)
            if not index:
                groups.add(source.group_id)
    return Cohort(train, validation)


def read_rgb(row: DetectionImage) -> Image.Image:
    with Image.open(row.image) as source:
        if source.size != row.size:
            raise TrainingError("Original image dimensions disagree with the Detection View.")
        return source.convert("RGB")


def yolo_rows(row: DetectionImage) -> list[tuple[int, tuple[float, float, float, float]]]:
    width, height = row.size
    return [
        (target.category_index, ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                                 (x1 - x0) / width, (y1 - y0) / height))
        for target in row.targets for x0, y0, x1, y1 in (target.xyxy,)
    ]


def box_xywh(row_box: Box) -> Box:
    x0, y0, x1, y1 = row_box
    return x0, y0, x1 - x0, y1 - y0


def coco_rows(rows: Iterable[DetectionImage], classes: tuple[str, ...], *, image_root: Path | None = None) -> dict:
    images, annotations = [], []
    for image_id, row in enumerate(rows, 1):
        source = row.targets[0].source
        filename = Path(relpath(row.image, image_root)) if image_root else row.image
        images.append({
            "id": image_id, "file_name": filename.as_posix(), "width": row.size[0], "height": row.size[1],
            "source_image_id": row.image_id, "group_id": source.group_id,
            "research_role": source.draft_split, "supplier_split": source.provider_split,
        })
        for target in row.targets:
            x0, y0, w, h = box_xywh(target.xyxy)
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": target.category_index + 1,
                "bbox": [x0, y0, w, h], "area": w * h, "iscrowd": 0,
                "source_annotation_id": target.annotation_id, "source_category_id": target.source.source_category,
                "object_state": target.source.object_state, "defect_family": target.source.family_target,
                "source_category_name": target.source.source_category_name,
            })
    return {
        "info": {}, "licenses": [], "images": images, "annotations": annotations,
        "categories": [{"id": index, "name": name, "supercategory": "inspection"}
                       for index, name in enumerate(classes, 1)],
    }


def export_coco(workspace: Workspace, cohort: Cohort, identity: str, mode: DetectionMode,
                classes: tuple[str, ...], *, protocol_identity: str | None = None) -> Path:
    inputs = [DATA_CONTRACT, "rfdetr-coco", identity, mode, classes, cohort.record()]
    if protocol_identity is not None:
        inputs.append(protocol_identity)
    key = digest_json(inputs)
    root = workspace.path(f"data/derived/ict-detection/{key}", writable=True)
    for role, rows in (("train", cohort.train), ("valid", cohort.validation)):
        target = workspace.path(f"data/derived/ict-detection/{key}/{role}/_annotations.coco.json", writable=True)
        payload = coco_rows(rows, classes, image_root=target.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if json.loads(target.read_bytes()) != payload:
                raise TrainingError("The cached RF-DETR annotation export does not match the prepared view.")
        else:
            for row in rows:
                with Image.open(row.image) as image:
                    if image.size != row.size:
                        raise TrainingError("Original image dimensions disagree with the Detection View.")
            atomic_write_json(target, payload)
    return root
