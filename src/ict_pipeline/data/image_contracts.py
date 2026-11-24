"""Canonical image-only dataset contracts."""

from math import isclose
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .model import Box, ImageSize
from .preprocessing.policy import NAMES, TARGET_IDS

SCHEMA_VERSION = 1
ADAPTER_VERSION = "aihub-71900-image-v2"
INTERNAL_ROLES = ("train", "selection", "calibration", "policy", "internal_test")
ROLE_SPLITS = {
    "train": "train", "selection": "internal_validation", "calibration": "internal_validation",
    "policy": "internal_validation", "internal_test": "internal_test",
    "external_development": "external_development", "external_test": "external_test",
}
State = Literal["present", "absent", "unknown"]
Status = Literal["source_labeled", "reviewed", "unlabeled", "held", "excluded"]
Scope = Literal["none", "partial", "complete"]
InternalRole = Literal["train", "selection", "calibration", "policy", "internal_test"]
ExternalRole = Literal["external_development", "external_test"]
Role = InternalRole | ExternalRole
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
Text = Annotated[str, Field(min_length=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True, allow_inf_nan=False)


class Groups(Contract):
    product: Text | None = None
    board: Text | None = None
    session: Text | None = None

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        for value in (self.product, self.board, self.session):
            if value is not None and (not value.isprintable() or value != value.strip()):
                raise ValueError("Group identifiers must be printable and trimmed.")
        return self


class Source(Contract):
    source_id: Identifier
    source_version: Identifier
    origin: Text
    usage: Text
    path: str | None = None
    input_directories: tuple[Text, ...] = ()
    role: Literal["internal"] | ExternalRole = "internal"
    group_namespace: Identifier | None = None

    @model_validator(mode="after")
    def check_provenance(self) -> Self:
        if not all(value.strip() and value.isprintable() for value in (self.origin, self.usage)):
            raise ValueError("A source needs printable origin and usage approval evidence.")
        return self


class Targets(Contract):
    classes: dict[str, State]
    other_defect: bool | None

    @property
    def has_known_target(self) -> bool:
        return self.other_defect is not None or any(state != "unknown" for state in self.classes.values())

    @property
    def any_defect(self) -> bool | None:
        if self.other_defect is True or "present" in self.classes.values():
            return True
        if self.other_defect is False and self.classes and all(v == "absent" for v in self.classes.values()):
            return False
        return None


class SampleReview(Contract):
    image_sha256: Hash
    annotation_evidence_sha256: Hash | None
    reason: Text
    status: Literal["reviewed", "unlabeled", "held", "excluded"] = "reviewed"
    targets: Targets | None = None
    bbox_scope: Scope | None = None
    groups: Groups | None = None

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if not self.reason.strip() or not self.reason.isprintable():
            raise ValueError("A review needs a printable reason.")
        if self.status != "reviewed" and (self.targets is not None or self.bbox_scope not in (None, "none")):
            raise ValueError("Unlabeled, held and excluded reviews cannot assign targets.")
        return self


class DuplicateReview(Contract):
    images: tuple[Hash, Hash]
    decision: Literal["same", "distinct"]
    reason: Text

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if self.images[0] == self.images[1] or not self.reason.strip() or not self.reason.isprintable():
            raise ValueError("A near-duplicate review needs distinct hashes and a printable reason.")
        return self


class DatasetPolicy(Contract):
    schema_version: Literal[1]
    label_policy_version: Identifier
    sources: Annotated[tuple[Source, ...], Field(min_length=1)]
    classes: Annotated[tuple[Identifier, ...], Field(min_length=3, max_length=5)] = tuple(NAMES)
    defect_categories: dict[str, str] = Field(default_factory=lambda: {str(k): v for k, v in TARGET_IDS.items()})
    normal_categories: tuple[int, ...] = tuple(range(1, 17))
    other_categories: tuple[int, ...] = tuple(i for i in range(17, 33) if i not in TARGET_IDS)
    seed: int
    internal_fractions: dict[InternalRole, Annotated[float, Field(gt=0, le=1)]] = Field(default_factory=dict)
    near_hamming: int = Field(default=4, ge=0, le=8)
    near_mae: float = Field(default=8.0, ge=0, le=255)
    sample_reviews: dict[Hash, SampleReview] = Field(default_factory=dict)
    duplicate_reviews: tuple[DuplicateReview, ...] = ()

    @model_validator(mode="after")
    def check_policy(self) -> Self:
        identities = {(s.source_id.casefold(), s.source_version.casefold()) for s in self.sources}
        if len(identities) != len(self.sources):
            raise ValueError("Source releases must be unique.")
        if (len(set(self.classes)) != len(self.classes) or set(self.defect_categories.values()) != set(self.classes)
                or {"normal", "other_defect"}.intersection(self.classes)):
            raise ValueError("Every ordered class must have a category mapping.")
        keys = self.defect_categories.keys()
        if any(not k.isascii() or not k.isdecimal() or k.startswith("0") for k in keys):
            raise ValueError("Source defect category keys must be positive decimal IDs.")
        categories = [*map(int, keys), *self.normal_categories, *self.other_categories]
        if len(categories) != len(set(categories)) or min(categories) <= 0:
            raise ValueError("Source category sets must be positive and disjoint.")
        if any(s.role == "internal" for s in self.sources) or self.internal_fractions:
            if "train" not in self.internal_fractions or not isclose(sum(self.internal_fractions.values()), 1):
                raise ValueError("Internal fractions must include train and sum to one.")
        for review in self.sample_reviews.values():
            if review.targets is not None and review.targets.classes.keys() != set(self.classes):
                raise ValueError("Reviewed targets must specify each representative class.")
        if len({tuple(sorted(r.images)) for r in self.duplicate_reviews}) != len(self.duplicate_reviews):
            raise ValueError("Near-duplicate reviews must be unique per image pair.")
        return self


class Region(Contract):
    source_category: int
    target: str | None  # None denotes other_defect
    xyxy: Box


class ImageRecord(Contract):
    schema_version: Literal[1] = SCHEMA_VERSION
    sample_id: Hash
    source_id: Identifier
    source_version: Identifier
    provider_split: str
    image: str
    image_sha256: Hash
    annotation: str | None
    annotation_sha256: Hash | None
    annotation_evidence_sha256: Hash | None
    size: ImageSize
    view: str | None
    source_categories: tuple[int, ...]
    review_status: Status
    targets: Targets
    any_defect: bool | None
    boxes: tuple[Region, ...]
    bbox_scope: Scope
    groups: Groups
    duplicate_group: Hash | None = None
    component: Hash | None = None
    split: str | None = None
    role: Role | None = None

    @model_validator(mode="after")
    def check_truth(self) -> Self:
        if self.any_defect is not self.targets.any_defect:
            raise ValueError("any_defect disagrees with class targets.")
        if self.review_status in ("unlabeled", "held", "excluded") and (
            self.targets.other_defect is not None or any(v != "unknown" for v in self.targets.classes.values())
            or self.boxes or self.bbox_scope != "none" or self.role is not None
        ):
            raise ValueError("Inactive records cannot carry official targets or roles.")
        if self.split != ROLE_SPLITS.get(self.role):
            raise ValueError("Split and evaluation role disagree.")
        if self.role is not None and (
            not self.targets.has_known_target
            or self.groups.board is None or self.groups.session is None or self.component is None
        ):
            raise ValueError("A split assignment requires known targets and verified group membership.")
        has_annotation = self.annotation is not None
        if has_annotation != (self.annotation_sha256 is not None) or has_annotation != (self.annotation_evidence_sha256 is not None):
            raise ValueError("Annotation references require a content hash.")
        width, height = self.size
        if width <= 0 or height <= 0 or (self.boxes and self.bbox_scope == "none"):
            raise ValueError("Invalid image dimensions or box scope.")
        for box in self.boxes:
            x1, y1, x2, y2 = box.xyxy
            positive = self.targets.other_defect is True if box.target is None else self.targets.classes.get(box.target) == "present"
            if not positive or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("Boxes require positive targets and in-bounds coordinates.")
        if self.bbox_scope == "complete":
            positive_targets = {name for name, state in self.targets.classes.items() if state == "present"}
            if self.targets.other_defect is True:
                positive_targets.add(None)
            if self.any_defect is None or self.targets.other_defect is None or "unknown" in self.targets.classes.values() or (
                {box.target for box in self.boxes} != positive_targets
            ):
                raise ValueError("Complete box scope requires exhaustive targets and boxes for every positive target.")
        return self
