"""Read the image and annotation portion of AI Hub SMT 71900."""

import hashlib
import json
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PureWindowsPath

from pydantic import ValidationError

from ..workspace import Workspace, digest_json, is_link
from .grouping import decoded_signature
from .image_contracts import DatasetPolicy, Groups, ImageRecord, Region, SampleReview, Scope, Source, Status, Targets
from .model import Box, DataError, ImageSize, xywh_to_xyxy
from .naming import MAIN_SOLDERING_TYPES, PREFIXES, translated

FOLDER = re.compile(r"^(train|validation|test)_(images|annotations)_soldering_(normal|defect)_(.+)$")
EXTENSIONS = {"images": {".jpg", ".jpeg", ".png"}, "annotations": {".json"}}
IMAGE_FIELDS = ("id", "file_name", "width", "height", "inspection_view", "product_id", "board_id", "session_id")
SOURCE_CATEGORY_TYPES = (
    "미납", "납부족", "납쇼트", "납볼", "납좌표밀림", "납형성불량",
    *MAIN_SOLDERING_TYPES[1:9], "납금감/핀홀", "납고드름",
)
SOURCE_CATEGORY_NAMES = {
    index: f"{state}_{label}"
    for index, (state, label) in enumerate(
        ((state, label) for state in ("정상", "불량") for label in SOURCE_CATEGORY_TYPES), 1,
    )
}
IMAGE_LABEL_PREFIXES = tuple(prefix for prefix, (_, kind) in PREFIXES.items() if kind != "sensors")
SENSOR_PREFIXES = tuple(prefix for prefix, (_, kind) in PREFIXES.items() if kind == "sensors")


@dataclass(frozen=True)
class InputPair:
    provider_split: str
    state: str
    images: tuple[str, ...]
    annotations: tuple[str, ...]


@dataclass(frozen=True)
class Discovery:
    pairs: list[InputPair]
    folder_issues: list[tuple[str, str]]


def discover(root: Workspace, input_directories: tuple[str, ...] = ()) -> Discovery:
    """Match by provider split, state, category directory and case-insensitive stem."""
    entries: dict[tuple[str, ...], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    folder_issues = []
    logical_folders = set()
    directories = [root.path(name) for name in input_directories] or [root.root]
    for i, directory in enumerate(directories):
        if not directory.is_dir() or any(
            directory.is_relative_to(other) or other.is_relative_to(directory) for other in directories[:i]
        ):
            raise DataError("Source input directories must exist and be disjoint.")
    for folder in sorted(folder for directory in directories for folder in directory.iterdir()):
        name = folder.name
        relative_folder = folder.relative_to(root.root).as_posix()
        if name.startswith(SENSOR_PREFIXES) or "_sensors_" in name.casefold():
            continue
        match = FOLDER.fullmatch(translated(name, all_soldering_types=True) or name)
        if match is None:
            if name.startswith(IMAGE_LABEL_PREFIXES) or "_images_" in name.casefold() or "_annotations_" in name.casefold() or (
                not is_link(folder.lstat()) and folder.is_dir()
                and any(p.suffix.lower() in (EXTENSIONS["images"] | EXTENSIONS["annotations"]) for p in folder.iterdir())
            ):
                folder_issues.append((relative_folder, "unrecognized_source_folder"))
            continue
        if not root.path(relative_folder).is_dir():
            raise DataError("A recognized image or annotation folder is not a directory.")
        split, kind, state, category = match.groups()
        identity = split, kind, state, category.casefold()
        if identity in logical_folders:
            folder_issues.append((relative_folder, "ambiguous_source_folder"))
        logical_folders.add(identity)
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in EXTENSIONS[kind]:
                relative = path.relative_to(root.root).as_posix()
                if not root.path(relative).is_file():
                    raise DataError("Expected a regular image or annotation file.")
                entries[split, state, category.casefold(), path.stem.casefold()][kind].append(relative)
    pairs = [
        InputPair(split, state, tuple(files["images"]), tuple(files["annotations"]))
        for (split, state, _, _), files in sorted(entries.items())
    ]
    return Discovery(pairs, folder_issues)


def _image_document(raw: bytes) -> tuple[object, str]:
    """Bind reviews to the image/label projection while retaining raw provenance separately."""
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return None, hashlib.sha256(raw).hexdigest()
    if not isinstance(doc, dict):
        return (), digest_json(doc)
    projected = {}
    for key, fields in (("images", IMAGE_FIELDS), ("annotations", ("image_id", "category_id", "bbox")),
                        ("categories", ("id", "name"))):
        if key in doc:
            value = doc[key]
            projected[key] = [
                {name: item[name] for name in fields if name in item} if isinstance(item, dict) else item
                for item in value
            ] if isinstance(value, list) else value
    return projected, digest_json(projected)


def _read_metadata(doc: object, filename: str, size: ImageSize) -> dict:
    if doc is None:
        raise ValueError("invalid_json")
    images = doc.get("images") if isinstance(doc, dict) else None
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError("invalid_image_metadata")
    meta = images[0]
    name = meta.get("file_name")
    if not isinstance(name, str) or PureWindowsPath(name).name.casefold() != filename.casefold():
        raise ValueError("image_label_mismatch")
    dimensions = meta.get("width"), meta.get("height")
    if any(type(value) is not int for value in dimensions) or dimensions != size:
        raise ValueError("image_size_mismatch")
    image_id = meta.get("id")
    if type(image_id) not in (int, str) or image_id == "":
        raise ValueError("invalid_image_id")
    return meta


def _read_targets(
    doc: dict, image_id: int | str, size: ImageSize, policy: DatasetPolicy,
) -> tuple[tuple[int, ...], tuple[Region, ...]]:
    annotations = doc.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError("invalid_annotations")
    declared_ids = _read_category_table(doc["categories"]) if "categories" in doc else None
    categories = set()
    boxes = []
    for ann in annotations:
        if not isinstance(ann, dict):
            raise ValueError("invalid_annotations")
        if type(ann.get("image_id")) is not type(image_id) or ann["image_id"] != image_id:
            raise ValueError("annotation_image_id_mismatch")
        category = ann.get("category_id")
        if type(category) is not int or (
            str(category) not in policy.defect_categories
            and category not in policy.normal_categories and category not in policy.other_categories
        ):
            raise ValueError("unmapped_category")
        if declared_ids is not None and category not in declared_ids:
            raise ValueError("undeclared_source_category")
        categories.add(category)
        raw_box = ann.get("bbox")
        if raw_box is None:
            continue
        coords = annotation_box(raw_box, size)
        if category not in policy.normal_categories:
            boxes.append(Region(source_category=category, target=policy.defect_categories.get(str(category)), xyxy=coords))
    return tuple(sorted(categories)), tuple(boxes)


def annotation_box(raw_box: object, size: ImageSize) -> Box:
    if not isinstance(raw_box, list) or len(raw_box) != 4 or any(type(v) not in (int, float) for v in raw_box):
        raise ValueError("invalid_bbox")
    try:
        coords = xywh_to_xyxy(tuple(map(float, raw_box)), size)
    except OverflowError:
        raise ValueError("invalid_bbox") from None
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError("invalid_bbox")
    return coords


def _read_category_table(categories: object) -> set[int]:
    if not isinstance(categories, list) or not categories:
        raise ValueError("invalid_source_categories")
    ids = set()
    for item in categories:
        if not isinstance(item, dict):
            raise ValueError("invalid_source_categories")
        category, name = item.get("id"), item.get("name")
        if type(category) is not int or category <= 0 or category in ids or not isinstance(name, str) or not name.strip():
            raise ValueError("invalid_source_categories")
        if category in SOURCE_CATEGORY_NAMES and name != SOURCE_CATEGORY_NAMES[category]:
            raise ValueError("source_category_name_mismatch")
        ids.add(category)
    return ids


def _decode(raw: bytes) -> tuple[ImageSize, tuple[int, bytes]]:
    from PIL import Image

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("unsupported_image_format")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("unsupported_multiframe_image")
                # An orientation tag cannot establish the coordinate system used by the annotator.
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("unverified_exif_orientation")
                image.load()
                return image.size, decoded_signature(image)
        except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ValueError("image_decode_error") from None


def observe(
    source: Source, pair: InputPair, files: dict[str, bytes], policy: DatasetPolicy,
) -> tuple[ImageRecord | None, tuple[int, bytes] | None, list[str]]:
    if len(pair.images) > 1 or len(pair.annotations) > 1:
        return None, None, ["ambiguous_image_label_mapping"]
    if not pair.images:
        return None, None, ["missing_image"]
    image = pair.images[0]
    raw = files[image]
    try:
        size, signature = _decode(raw)
    except ValueError as exc:
        return None, None, [str(exc)]

    sample_id = digest_json([source.source_id, source.source_version, image])
    image_sha = hashlib.sha256(raw).hexdigest()
    annotation = pair.annotations[0] if pair.annotations else None
    annotation_sha = hashlib.sha256(files[annotation]).hexdigest() if annotation else None
    document, evidence_sha = _image_document(files[annotation]) if annotation else (None, None)
    review = policy.sample_reviews.get(sample_id)
    issues = []
    if review and (review.image_sha256 != image_sha or review.annotation_evidence_sha256 != evidence_sha):
        issues.append("stale_sample_review")
        review = None
    meta, categories, boxes = {}, (), ()
    valid_annotation = False
    if annotation is None:
        issues.append("missing_annotation")
    else:
        try:
            meta = _read_metadata(document, Path(image).name, size)
            categories, boxes = _read_targets(document, meta["id"], size, policy)
            valid_annotation = True
        except ValueError as exc:
            issues.append(str(exc))
    classes = {policy.defect_categories[str(cid)] for cid in categories if str(cid) in policy.defect_categories}
    other = bool(set(categories).intersection(policy.other_categories))
    targets = Targets(classes={name: "present" if name in classes else "unknown" for name in policy.classes},
                      other_defect=True if other else None)
    status: Status = "source_labeled" if targets.any_defect else "unlabeled"
    if annotation and not valid_annotation:
        status = "excluded"
    elif (pair.state == "normal" and targets.any_defect) or (pair.state == "defect" and categories and not targets.any_defect):
        issues.append("provider_label_conflict")
        status = "held"
    normal_without_review = bool(categories) and status == "unlabeled"
    scope: Scope = "partial" if boxes else "none"
    if review:
        status, targets, boxes, scope = _apply_review(review, status, targets, boxes, scope, valid_annotation)
        targets = Targets(classes={name: targets.classes[name] for name in policy.classes}, other_defect=targets.other_defect)
        issues.append(f"review_{status}")
    if normal_without_review and targets.any_defect is None:
        issues.append("normal_requires_image_level_review")
    if status in ("unlabeled", "held", "excluded"):
        targets = Targets(classes=dict.fromkeys(policy.classes, "unknown"), other_defect=None)
        boxes, scope = (), "none"
    try:
        groups = review.groups if review and review.groups is not None else Groups(
            product=meta.get("product_id"), board=meta.get("board_id"), session=meta.get("session_id"),
        )
    except ValidationError:
        issues.append("invalid_group_metadata")
        groups = Groups()
    if groups.board is None or groups.session is None:
        issues.append("unverified_group_membership")
    view = meta.get("inspection_view")
    if view is not None and (not isinstance(view, str) or not view.strip() or not view.isprintable()):
        issues.append("invalid_inspection_view")
        view = None
    return ImageRecord(
        sample_id=sample_id, source_id=source.source_id, source_version=source.source_version,
        provider_split=pair.provider_split, image=image, image_sha256=image_sha,
        annotation=annotation, annotation_sha256=annotation_sha, annotation_evidence_sha256=evidence_sha, size=size, view=view,
        source_categories=categories, review_status=status, targets=targets, any_defect=targets.any_defect,
        boxes=boxes, bbox_scope=scope, groups=groups,
    ), signature, issues


def _apply_review(
    review: SampleReview, status: Status, targets: Targets, boxes: tuple[Region, ...], scope: Scope,
    valid_annotation: bool,
) -> tuple[Status, Targets, tuple[Region, ...], Scope]:
    if review.status == "reviewed" and (status == "held" or not valid_annotation) and review.targets is None:
        raise DataError("Reviewing a conflicted or missing annotation requires explicit targets.")
    if review.targets is not None:
        targets = review.targets
    if review.bbox_scope is not None:
        scope = review.bbox_scope
    if scope == "none":
        boxes = ()
    return review.status, targets, boxes, scope
