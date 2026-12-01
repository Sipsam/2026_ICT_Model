"""Configuration for sequential Architecture D inspection."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..data.model import Box
from ..data.prepared_dataset import DetectionMode
from .contracts import Contract, Identifier, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, Probability, SchemaVersion

SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ArtifactReference(Contract):
    reference: str
    sha256: SHA256


class ModelReference(Contract):
    run: str
    sha256: SHA256
    checkpoint: Literal["best", "last"] | None = None
    calibration: ArtifactReference | None = None
    policy: ArtifactReference | None = None


class DetectionReference(ModelReference):
    task: DetectionMode


class InspectionProfile(Contract):
    max_bytes: int = Field(default=MAX_IMAGE_BYTES, ge=1, le=MAX_IMAGE_BYTES)
    max_pixels: int = Field(default=MAX_IMAGE_PIXELS, ge=1, le=MAX_IMAGE_PIXELS)
    max_heatmap_pixels: int = Field(default=MAX_IMAGE_PIXELS, ge=1, le=MAX_IMAGE_PIXELS)
    min_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    accepted_domains: tuple[Identifier, ...] = ()
    expected_regions: tuple[Box, ...] = Field(default=(), max_length=300)
    coverage_iou: Annotated[float, Field(gt=0, le=1)] | None = None
    coverage_reference: Identifier | None = None

    @model_validator(mode="after")
    def check_coverage(self):
        if self.expected_regions:
            if self.coverage_iou is None or self.coverage_reference is None:
                raise ValueError("Expected regions require an IoU criterion and a profile evidence reference.")
            if any(not (0 <= x0 < x1 and 0 <= y0 < y1) for x0, y0, x1, y1 in self.expected_regions):
                raise ValueError("Expected regions require positive pixel-edge xyxy geometry.")
        elif self.coverage_iou is not None or self.coverage_reference is not None:
            raise ValueError("Coverage criteria require expected regions.")
        return self


class FusionPolicy(Contract):
    detection_raw_floor: float = Field(ge=0.001, le=1)
    roi_raw_floor: Probability | None = None
    max_rois: int = Field(ge=1, le=300)
    box_boundary: Literal["clip", "reject"] = "clip"
    minimum_roi_side: int = Field(default=1, ge=1)
    context_margin_pixels: int = Field(default=0, ge=0, le=1024)
    overlap_iou: float = Field(default=0.9, gt=0, le=1)
    conflict: Literal["review_required", "defective"] = "review_required"
    threshold_source: Identifier | None = None
    detection_defect_raw_threshold: Probability | None = None
    classification_defect_raw_threshold: Probability | None = None
    anomaly_raw_threshold: float | None = None

    @model_validator(mode="after")
    def check_thresholds(self):
        if self.roi_raw_floor is not None and self.roi_raw_floor < self.detection_raw_floor:
            raise ValueError("ROI score floor must meet the detector capture floor.")
        if any(value is not None for value in (self.detection_defect_raw_threshold,
                                               self.classification_defect_raw_threshold, self.anomaly_raw_threshold)):
            if self.threshold_source is None:
                raise ValueError("Research thresholds require a source.")
        if (self.detection_defect_raw_threshold is not None
                and self.detection_defect_raw_threshold < self.detection_raw_floor):
            raise ValueError("Detector raw defect threshold must meet the capture floor.")
        return self


class VisualConfig(Contract):
    schema_version: SchemaVersion = 1
    draft: str
    dataset_identity: SHA256
    development_protocol_identity: SHA256 | None = None
    detector: DetectionReference
    classifier: ModelReference
    anomaly: ModelReference
    fusion: FusionPolicy
    profile: InspectionProfile = InspectionProfile()
    eligibility: Literal["research", "deployment"] = "research"
    allow_supplied_roi_diagnostics: bool = False

    @model_validator(mode="after")
    def check_sources(self):
        for model, threshold in (
            (self.detector, self.fusion.detection_defect_raw_threshold),
            (self.classifier, self.fusion.classification_defect_raw_threshold),
            (self.anomaly, self.fusion.anomaly_raw_threshold),
        ):
            if model.policy and threshold is not None:
                raise ValueError("Choose a pinned policy or an explicit raw threshold for each model.")
        if self.eligibility == "deployment" and (self.allow_supplied_roi_diagnostics or self.fusion.threshold_source):
            raise ValueError("Deployment mode requires deployment-eligible evidence.")
        return self
