"""Read-only Architecture D views of one prepared object research draft."""

import hashlib
import json
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from math import ceil, floor, isfinite
from pathlib import Path
from typing import Literal

from ..evaluation.metrics import box_iou
from ..workspace import Workspace, digest_json, is_link
from .aihub_images import SOURCE_CATEGORY_NAMES, _read_metadata, annotation_box
from .image_contracts import ADAPTER_VERSION, Source
from .image_dataset import source_path
from .model import Box, DataError, ImageSize
from .object_dataset import CROP_CONTRACT, ObjectSample, _load_draft, validate_object_groups
from .preprocessing.common import raw_file_sha256
from .preprocessing.policy import CLASSES

CLASSIFICATION_CLASSES = ("normal", "cold_solder", "misalignment", "short", "missing", "tombstone")
REGION_CLASSES = ("inspection_region",)
DEFECT_CLASSES = (*CLASSIFICATION_CLASSES, "other_defect")
PAIR_FAMILIES = {cid: family for normal, defect, family in CLASSES.values() for cid in (normal, defect)}
ResearchSplit = Literal["train", "validation"]
DetectionMode = Literal["inspection_region", "defect_aware"]
AnomalyCohort = Literal[
    "verified_normal_training", "supplier_normal_research_training", "normal_research_validation",
    "known_defect_evaluation", "other_defect_evaluation", "unseen_defect_evaluation",
    "pending_review", "out_of_domain_evaluation",
]
ANOMALY_COHORTS = (
    "verified_normal_training", "supplier_normal_research_training", "normal_research_validation",
    "known_defect_evaluation", "other_defect_evaluation", "unseen_defect_evaluation",
    "pending_review", "out_of_domain_evaluation",
)
VIEW_SCHEMA = 1


@dataclass(frozen=True)
class DetectionTarget:
    source: ObjectSample
    category_index: int
    original_xywh: Box
    annotation_id: int | str | None

    @property
    def xyxy(self) -> Box:
        assert self.source.bbox_xyxy is not None
        return self.source.bbox_xyxy


@dataclass(frozen=True)
class DetectionImage:
    image_id: str
    image: Path
    size: ImageSize
    targets: tuple[DetectionTarget, ...]
    pending: tuple[ObjectSample, ...]
    background_verified: Literal[False] = False


@dataclass(frozen=True)
class ClassificationSample:
    source: ObjectSample
    crop: Path
    class_index: int


def _class_index(row: ObjectSample) -> int | None:
    family = PAIR_FAMILIES.get(row.source_category)
    if family is None or row.disposition == "review":
        return None
    if row.object_state == "normal":
        return 0
    return CLASSIFICATION_CLASSES.index("missing" if family == "missing_component" else family)


def _classification_target(row: ObjectSample) -> int | None:
    return _class_index(row) if row.disposition == "target" else None


def _cohort(row: ObjectSample) -> AnomalyCohort | None:
    if row.disposition == "review":
        return "pending_review"
    if row.object_state == "normal":
        return "supplier_normal_research_training" if row.draft_split == "train" else "normal_research_validation"
    if row.draft_split == "validation":
        return "known_defect_evaluation" if _class_index(row) is not None else "other_defect_evaluation"
    return None


def _hash(value: str | None) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class PreparedDataset:
    """Validate draft structure once, then derive all views from the same immutable rows.

    The research schema supplies neither object-level review evidence nor formal holdouts.
    File fingerprints are verified on request, separately from path and manifest checks.
    """

    def __init__(self, workspace: Workspace, draft: str, *, expected_identity: str | None = None):
        self.workspace, self.draft = workspace, draft
        metadata, rows = _load_draft(workspace, draft)
        if metadata.get("adapter_version", ADAPTER_VERSION) != ADAPTER_VERSION or not rows:
            raise DataError("Unsupported or empty object research draft.")
        self.identity = digest_json({"view_schema": VIEW_SCHEMA, "crop_contract": CROP_CONTRACT, "draft": metadata})
        if expected_identity is not None and self.identity != expected_identity:
            raise DataError("Prepared Dataset identity mismatch.")
        self._metadata = metadata
        self._images: dict[str, list[ObjectSample]] = defaultdict(list)
        self._roots = {}
        self._input_directories = {}
        for entry in metadata["sources"]:
            source = Source.model_validate_json(json.dumps({k: entry[k] for k in Source.model_fields if k in entry}))
            key = source.source_id, source.source_version
            if source.role != "internal" or key in self._roots or not _hash(entry["input_fingerprint"]):
                raise DataError("Invalid object draft source provenance.")
            self._roots[key] = source_path(workspace, source).relative_to(workspace.root).as_posix()
            self._input_directories[key] = tuple(f"{folder}/" for folder in source.input_directories)
        validate_object_groups(rows.values(), metadata["duplicate_evidence"])
        mapped_defects = metadata.get("object_policy", {}).get(
            "defect_categories", {str(defect): family for _, defect, family in CLASSES.values()}
        )
        paired = {cid: family for defect, family in mapped_defects.items()
                  for cid in (int(defect), int(defect) - 16)}
        origins = {}
        for row in rows.values():
            if row.crop_root is not None and row.crop_root not in origins:
                origins[row.crop_root] = _load_draft(workspace, row.crop_root)[1]
            self._validate_object(row, origins, paired)
            self._images[row.image_id].append(row)
        if (Counter(row.disposition for row in rows.values()) != metadata["disposition"]
                or len(self._images) != metadata["images_with_objects"]
                or len(self._images) > metadata["images"]):
            raise DataError("Prepared Dataset summary disagrees with the object manifest.")
        self._rows = rows
        self._validate_references()

    def _validate_object(
        self, row: ObjectSample, origins: dict[str, dict[str, ObjectSample]], paired: dict[int, str],
    ) -> None:
        if ((row.source_id, row.source_version) not in self._roots or
                row.image_id != digest_json([row.source_id, row.source_version, row.image]) or
                not all(map(_hash, (row.image_sha256, row.annotation_sha256, row.group_id))) or
                row.annotation_index < 0):
            raise DataError("Invalid object source identity.")
        if row.disposition == "review":
            if any(v is not None for v in (row.crop, row.crop_root, row.crop_sha256, row.crop_xyxy, row.bbox_xyxy,
                                           row.family_target, row.binary_target)) or not row.reason:
                raise DataError("Pending review objects cannot supply boxes, crops or targets.")
            return
        box = row.bbox_xyxy
        if (box is None or not all(map(isfinite, box)) or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
                or row.crop_xyxy != (floor(box[0]), floor(box[1]), ceil(box[2]), ceil(box[3]))
                or row.crop is None or not _hash(row.crop_sha256)):
            raise DataError("Invalid object box or crop contract.")
        cid = row.source_category
        if (cid not in SOURCE_CATEGORY_NAMES or row.source_category_name != SOURCE_CATEGORY_NAMES[cid]
                or row.object_state != ("defect" if cid > 16 else "normal")):
            raise DataError("Invalid paired source category or object state.")
        if (row.disposition == "target") != (row.family_target is not None) or row.family_target != paired.get(cid) or (
            row.binary_target != (int(row.object_state == "defect") if row.family_target is not None else None)
        ):
            raise DataError("Invalid prepared object target.")
        if row.crop_root is not None:
            origin = origins[row.crop_root].get(row.object_id)
            if (origin is None or origin.crop_root is not None or
                    (origin.image_sha256, origin.crop, origin.crop_xyxy, origin.crop_sha256) !=
                    (row.image_sha256, row.crop, row.crop_xyxy, row.crop_sha256)):
                raise DataError("Reused crop does not match its owning draft.")

    def _source_reference(self, row: ObjectSample, relative: str) -> str:
        return f"{self._roots[row.source_id, row.source_version]}/{relative}"

    def _crop_reference(self, row: ObjectSample) -> str:
        return f"{row.crop_root or self.draft}/{row.crop}"

    def _file(self, reference: str) -> Path:
        path = self.workspace.path(reference)
        if not path.is_file():
            raise DataError("A prepared dataset source or crop reference is missing.")
        return path

    def _validate_references(self) -> None:
        # Share directory safety checks within this scan. Accessors resolve paths again when used.
        parents: dict[str, Path] = {}

        def check(reference: str) -> None:
            parent, _, name = reference.rpartition("/")
            self.workspace.relative_parts(name)
            if parent not in parents:
                parents[parent] = self.workspace.path(parent)
            try:
                info = (parents[parent] / name).lstat()
            except FileNotFoundError:
                raise DataError("A prepared dataset source or crop reference is missing.") from None
            if is_link(info) or not stat.S_ISREG(info.st_mode):
                raise DataError("A prepared dataset reference must be a regular file without links.")

        for objects in self._images.values():
            first = objects[0]
            identity = (first.source_id, first.source_version, first.provider_split, first.image,
                        first.image_sha256, first.annotation, first.annotation_sha256)
            directories = self._input_directories[first.source_id, first.source_version]
            if directories and not (first.image.startswith(directories) and first.annotation.startswith(directories)):
                raise DataError("Prepared Dataset reference is outside the declared source inputs.")
            check(self._source_reference(first, first.image))
            check(self._source_reference(first, first.annotation))
            for row in objects:
                if (row.source_id, row.source_version, row.provider_split, row.image, row.image_sha256,
                        row.annotation, row.annotation_sha256) != identity:
                    raise DataError("Inconsistent source references within an image.")
                if row.crop is not None:
                    check(self._crop_reference(row))

    def detection_image(self, image_id: str, mode: DetectionMode = "inspection_region") -> DetectionImage:
        """Resolve original geometry from the fingerprinted annotation as an image is consumed."""
        if mode not in ("inspection_region", "defect_aware"):
            raise ValueError("Unknown detection view.")
        objects = self._images[image_id]
        first = objects[0]
        image = self._file(self._source_reference(first, first.image))
        targets, pending = [], []
        # Review-only images can have unusable annotation metadata and are not detection inputs.
        if all(row.disposition == "review" for row in objects):
            raise DataError("This image has no valid annotated inspection region.")
        raw = self._file(self._source_reference(first, first.annotation)).read_bytes()
        if hashlib.sha256(raw).hexdigest() != first.annotation_sha256:
            raise DataError("Source annotation fingerprint mismatch.")
        doc = json.loads(raw.decode("utf-8-sig"))
        meta = doc["images"][0]
        size = meta["width"], meta["height"]
        if min(size) <= 0:
            raise DataError("Invalid source image dimensions.")
        _read_metadata(doc, image.name, size)
        annotations = doc["annotations"]
        if len(annotations) != len(objects):
            raise DataError("Source annotation count disagrees with the object manifest.")
        for row in objects:
            if row.disposition == "review":
                pending.append(row)
                continue
            ann = annotations[row.annotation_index]
            box = annotation_box(ann["bbox"], size)
            if (box != row.bbox_xyxy or ann["category_id"] != row.source_category
                    or type(ann["image_id"]) is not type(meta["id"]) or ann["image_id"] != meta["id"]):
                raise DataError("Detection target disagrees with its source annotation.")
            index = 0
            if mode == "defect_aware" and row.object_state == "defect":
                index = _class_index(row)
                if index is None:
                    index = DEFECT_CLASSES.index("other_defect")
            ann_id = ann.get("id")
            targets.append(DetectionTarget(row, index, tuple(ann["bbox"]), ann_id if type(ann_id) in (str, int) else None))
        return DetectionImage(image_id, image, size, tuple(targets), tuple(pending))

    def detection_view(self, split: ResearchSplit, mode: DetectionMode = "inspection_region", *,
                       include_source: Callable[[ObjectSample], bool] | None = None) -> Iterator[DetectionImage]:
        for image_id, rows in self._images.items():
            if (rows[0].draft_split == split and (include_source is None or include_source(rows[0]))
                    and any(row.disposition != "review" for row in rows)):
                yield self.detection_image(image_id, mode)

    def classification_view(self, split: ResearchSplit) -> Iterator[ClassificationSample]:
        for row in self._rows.values():
            if row.draft_split == split and (index := _classification_target(row)) is not None:
                yield ClassificationSample(row, self._file(self._crop_reference(row)), index)

    def anomaly_view(self, cohort: AnomalyCohort) -> Iterator[tuple[ObjectSample, Path | None]]:
        if cohort not in ANOMALY_COHORTS:
            raise ValueError("Unknown anomaly cohort.")
        for row in self._rows.values():
            if _cohort(row) == cohort:
                yield row, self._file(self._crop_reference(row)) if row.crop is not None else None

    def overlapping_annotations(self, image_id: str, *, minimum_iou: float = 0.8
                                ) -> Iterator[tuple[ObjectSample, ObjectSample, float]]:
        if not 0 < minimum_iou <= 1:
            raise ValueError("Minimum IoU must be in (0, 1].")
        for left, right in combinations(self._images[image_id], 2):
            if left.bbox_xyxy is not None and right.bbox_xyxy is not None:
                overlap = box_iou(left.bbox_xyxy, right.bbox_xyxy)
                if overlap >= minimum_iou:
                    yield left, right, overlap

    def verify_sample(self, count: int) -> dict[str, int]:
        """Verify up to count deterministic image/annotation pairs and their referenced crops."""
        if count < 0:
            raise ValueError("Sample count must be nonnegative.")
        checked = {"images": 0, "annotations": 0, "crops": 0, "detection_images": 0}
        image_ids = sorted(self._images)
        actual = min(count, len(image_ids))
        for index in range(actual):
            image_id = image_ids[index * len(image_ids) // actual]
            rows = self._images[image_id]
            first = rows[0]
            image = self._file(self._source_reference(first, first.image))
            if raw_file_sha256(image) != first.image_sha256:
                raise DataError("Prepared dataset image fingerprint mismatch.")
            checked["images"] += 1
            if any(row.crop is not None for row in rows):
                self.detection_image(image_id)
                checked["detection_images"] += 1
            else:
                annotation = self._file(self._source_reference(first, first.annotation))
                if raw_file_sha256(annotation) != first.annotation_sha256:
                    raise DataError("Source annotation fingerprint mismatch.")
            checked["annotations"] += 1
            for row in rows:
                if row.crop is not None:
                    if raw_file_sha256(self._file(self._crop_reference(row))) != row.crop_sha256:
                        raise DataError("Prepared dataset crop fingerprint mismatch.")
                    checked["crops"] += 1
        return checked

    def pixel_fingerprints(self) -> set[str]:
        """Return recorded byte fingerprints without rereading the referenced pixels."""
        return {row.image_sha256 for row in self._rows.values()} | {
            row.crop_sha256 for row in self._rows.values() if row.crop_sha256 is not None
        }

    def summary(self) -> dict:
        valid = [row for row in self._rows.values() if row.disposition != "review"]
        classification = [row for row in valid if _classification_target(row) is not None]
        anomaly = {cohort: [] for cohort in ANOMALY_COHORTS}
        for row in self._rows.values():
            if (cohort := _cohort(row)) is not None:
                anomaly[cohort].append(row)
        linked = sum(len(list(self.overlapping_annotations(image_id))) for image_id in self._images)
        by_hash = defaultdict(set)
        group_by_hash = {}
        for rows in self._images.values():
            first = rows[0]
            by_hash[first.image_sha256].add(first.provider_split)
            group_by_hash[first.image_sha256] = first.group_id
        evidence = self._metadata["duplicate_evidence"]
        cross_pairs = []
        for pair in evidence["near"]:
            left, right = pair["images"]
            if by_hash[left] and by_hash[right] and len(by_hash[left] | by_hash[right]) > 1:
                cross_pairs.append(pair)
        pending_images = {row.image_id for row in anomaly["pending_review"]}
        return {
            "prepared_dataset_id": self.identity,
            "view_schema": VIEW_SCHEMA,
            "role_scope": "internal_research_draft",
            "official_evaluation_roles": [],
            "manifest_sha256": self._metadata["manifest_sha256"],
            "metadata_fingerprint_recorded": "metadata_sha256" in self._metadata,
            "crop_contract": CROP_CONTRACT,
            "draft": _counts(self._rows.values()),
            "audited_images": self._metadata["images"],
            "groups": len({row.group_id for row in self._rows.values()}),
            "exact_duplicate_groups": len(evidence["exact"]),
            "near_duplicate_candidates": len(evidence["near"]),
            "near_candidates_crossing_supplier_splits": len(cross_pairs),
            "draft_groups_with_cross_supplier_near_candidates": len(
                {group_by_hash[pair["images"][0]] for pair in cross_pairs}
            ),
            "detection": {
                **_counts(valid), "inspection_region_classes": REGION_CLASSES, "defect_aware_classes": DEFECT_CLASSES,
                "background_verified": False,
                "images_with_pending_annotations": len(pending_images),
                "images_with_only_pending_annotations": sum(
                    all(row.disposition == "review" for row in self._images[image_id]) for image_id in pending_images
                ),
                "overlapping_annotation_pairs_iou_at_least_0_8": linked,
            },
            "classification": {**_counts(classification), "classes": CLASSIFICATION_CLASSES},
            "anomaly": {
                **_counts(row for row in valid if _cohort(row) is not None),
                "cohorts": {cohort: _counts(rows) for cohort, rows in anomaly.items()},
                "supplier_normal_candidates_all_splits": _counts(row for row in valid if row.object_state == "normal"),
                "known_defect_candidates_all_splits": _counts(row for row in classification if row.object_state == "defect"),
                "other_defect_candidates_all_splits": _counts(
                    row for row in valid if row.object_state == "defect" and _class_index(row) is None
                ),
            },
            "referenced_crops": len(valid),
            "crops_owned_by_prior_drafts": sum(row.crop_root is not None for row in valid),
        }


def _counts(rows: Iterable[ObjectSample]) -> dict:
    splits = defaultdict(list)
    suppliers = defaultdict(list)
    total = 0
    images = set()
    for row in rows:
        total += 1
        images.add(row.image_id)
        splits[row.draft_split].append(row.image_id)
        suppliers[row.provider_split].append(row.image_id)

    def breakdown(groups):
        return {key: {"objects": len(ids), "images": len(set(ids))} for key, ids in sorted(groups.items())}

    return {"objects": total, "images": len(images),
            "research_splits": breakdown(splits), "supplier_splits": breakdown(suppliers)}
