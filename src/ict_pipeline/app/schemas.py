"""Application API DTOs, identifiers, and timestamp normalization."""

import re
from datetime import UTC, datetime
from typing import Annotated, Generic, Literal, TypeVar
from unicodedata import normalize
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BeforeValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..api.schemas import ErrorInfo
from ..api.visual_app import Decision, InspectionResponse

Defect = Literal["cold_solder", "misalignment", "short", "missing", "tombstone"]
Judgment = Literal["normal", "defective"]
Execution = Literal["complete", "incomplete", "failed"]
SourceKind = Literal["direct_image", "spreadsheet"]
ReviewStatus = Literal["pending", "reviewed", "optional"]
T = TypeVar("T")


def utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def now() -> str:
    return utc(datetime.now(UTC))


def code(value: str) -> str:
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
        raise ValueError("Use an ASCII product or process code.")
    return value.upper()


def external_id(value: str) -> str:
    value = normalize("NFC", value.strip())
    if not value or len(value) > 128 or not value.isprintable():
        raise ValueError("Use a printable external identifier up to 128 characters.")
    return value


def require_timestamp(value):
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})", value):
        raise ValueError("Use an RFC 3339 timestamp with an offset.")
    return value


Timestamp = Annotated[AwareDatetime, BeforeValidator(require_timestamp)]
Code = Annotated[str, AfterValidator(code)]
ExternalId = Annotated[str, AfterValidator(external_id)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128),
                 AfterValidator(external_id)]
Hash = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    next_cursor: str | None = None


class MetadataInput(Input):
    code: Code
    name: Name


class MetadataPatch(Input):
    name: Name | None = None
    active: Annotated[bool, Field(strict=True)] | None = None

    @model_validator(mode="after")
    def has_changes(self):
        if not self.model_fields_set or any(getattr(self, field) is None for field in self.model_fields_set):
            raise ValueError("Provide a name or active state.")
        return self


class Metadata(BaseModel):
    id: UUID
    code: str
    name: str
    active: bool


class InspectionInput(Input):
    product_code: Code
    process_code: Code
    inspected_at: Timestamp
    source_id: ExternalId | None = None
    domain: ExternalId | None = None


class SubmissionInput(Input):
    items: list[InspectionInput] = Field(min_length=1, max_length=32)


class SubmissionItem(BaseModel):
    index: int
    inspection_id: UUID | None = None
    error: ErrorInfo | None = None


class Submission(BaseModel):
    id: UUID
    state: Literal["running", "completed", "interrupted"]
    item_count: int
    completed_count: int
    items: list[SubmissionItem]


class ReviewInput(Input):
    expected_revision: Annotated[int, Field(ge=0, strict=True)]
    final_judgment: Judgment
    final_defect_type: Defect | None = None
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=4000)]

    @model_validator(mode="after")
    def valid_decision(self):
        if self.final_judgment == "normal" and self.final_defect_type is not None:
            raise ValueError("Normal reviews have no defect type.")
        if self.final_judgment == "defective" and self.final_defect_type is None and not self.note:
            raise ValueError("Explain an untyped defect.")
        return self


class Review(BaseModel):
    inspection_id: UUID
    revision: int
    reviewer_id: str
    reviewer_user_id: str | None
    previous_revision: int | None
    final_judgment: Judgment
    final_defect_type: Defect | None
    note: str
    reviewed_at: str


class InspectionSummary(BaseModel):
    created_by: str | None
    id: UUID
    product: Metadata
    process: Metadata
    inspected_at: str
    source_kind: SourceKind
    source_id: str | None
    ai_judgment: Decision | None
    ai_defect_types: list[Defect]
    unknown_anomaly: bool
    execution_status: Execution | None
    bundle_id: Hash | None
    external_judgment: Judgment | None
    external_defect_type: Defect | None
    human_final_judgment: Judgment | None
    human_final_defect_type: Defect | None
    review_status: ReviewStatus
    review_revision: int
    display_judgment: Decision | None
    image_available: bool


class ImageDescriptor(BaseModel):
    width: int
    height: int
    media_type: str
    sha256: Hash
    original_filename: str | None
    byte_size: int
    url: str


class ImportOrigin(BaseModel):
    job_id: UUID
    source_namespace: str
    row_number: int
    original_values: list[str | None]


class InspectionDetail(InspectionSummary):
    image: ImageDescriptor | None
    ai_evidence: InspectionResponse | None
    inference_error: ErrorInfo | None
    inference_reason_codes: list[str]
    inference_elapsed_ms: float | None
    latest_review: Review | None
    import_origin: ImportOrigin | None


class InspectionFilters(Input):
    model_config = ConfigDict(populate_by_name=True)

    from_: Timestamp | None = Field(default=None, alias="from")
    to: Timestamp | None = None
    product_code: Code | None = None
    process_code: Code | None = None
    defect_type: Defect | Literal["unknown_anomaly", "unspecified"] | None = None
    judgment: Decision | None = None
    ai_judgment: Decision | None = None
    final_judgment: Judgment | None = None
    review_status: ReviewStatus | None = None
    source_kind: SourceKind | None = None
    execution_status: Execution | None = None
    bundle_id: Hash | None = None


class InspectionPageFilters(InspectionFilters):
    cursor: str | None = Field(default=None, max_length=512)
    limit: int | None = Field(default=None, ge=1, le=100)


class ColumnMapping(Input):
    product_code: Annotated[int, Field(ge=0, lt=64, strict=True)]
    inspected_at: Annotated[int, Field(ge=0, lt=64, strict=True)]
    process_code: Annotated[int, Field(ge=0, lt=64, strict=True)]
    judgment: Annotated[int, Field(ge=0, lt=64, strict=True)]
    defect_type: Annotated[int, Field(ge=0, lt=64, strict=True)]
    source_id: Annotated[int, Field(ge=0, lt=64, strict=True)] | None = None

    @model_validator(mode="after")
    def distinct(self):
        columns = self.model_dump(exclude_none=True).values()
        if len(columns) != len(set(columns)):
            raise ValueError("Choose distinct columns.")
        return self


class ImportMapping(Input):
    sheet: str = Field(min_length=1, max_length=128)
    columns: ColumnMapping
    judgment_values: dict[ExternalId, Judgment] = Field(max_length=100)
    defect_values: dict[ExternalId, Defect | None] = Field(max_length=100)
    source_namespace: ExternalId
    timezone: str = Field(max_length=128)
    product_values: dict[ExternalId, Code] = Field(default_factory=dict, max_length=100)
    process_values: dict[ExternalId, Code] = Field(default_factory=dict, max_length=100)


class ImportSheet(BaseModel):
    name: str
    columns: list[str]
    sample_rows: list[list[str | None]]


class ImportCommit(Input):
    plan_id: Hash
    duplicate_policy: Literal["skip_identical"]


class ImportResult(BaseModel):
    job_id: UUID
    imported_count: int
    duplicate_count: int
    committed_at: str


class ImportJob(BaseModel):
    id: UUID
    status: Literal["uploaded", "previewed", "committed"]
    expires_at: str
    sheets: list[ImportSheet]
    result: ImportResult | None


class RowError(BaseModel):
    row_number: int
    field: str
    code: str


class ImportPreview(BaseModel):
    plan_id: Hash | None
    row_count: int
    valid_count: int
    duplicate_count: int
    error_count: int
    sample_rows: list[dict[str, str | None]]
    errors: list[RowError]


class Agreement(BaseModel):
    numerator: int
    denominator: int
    sample_count: int
    rate: float | None


class Summary(BaseModel):
    total: int
    normal: int
    defective: int
    review_required: int
    inference_failed: int
    ai_counts: dict[Decision, int]
    human_counts: dict[Judgment, int]
    ai_human_agreement: Agreement


class TypeFrequency(BaseModel):
    code: Defect
    name: str
    count: int
    proportion: float | None


class Distribution(BaseModel):
    types: list[TypeFrequency]
    occurrence_count: int
    untyped_inspection_count: int
    unknown_anomaly_inspection_count: int
    known_defect_region_count: int


class Volume(BaseModel):
    date: str
    total: int
    normal: int
    defective: int
    review_required: int
    inference_failed: int


class GroupStats(BaseModel):
    code: str
    total: int
    normal: int
    defective: int
    review_backlog: int


class DefectDay(BaseModel):
    date: str
    defect_type: Defect
    count: int


class Recurrence(BaseModel):
    product_code: str
    process_code: str
    defect_type: Defect
    occurrence_count: int
    occurrence_days: int
    last_occurrence: str
    days: list[DefectDay]


class Dashboard(BaseModel):
    summary: Summary
    recent_inspections: list[InspectionSummary]
    distribution: Distribution
    trend: list[Volume]
    top_defects: list[TypeFrequency]
    recent_history: list[InspectionSummary]


class Analytics(BaseModel):
    by_product: list[GroupStats]
    by_process: list[GroupStats]
    defect_trend: list[DefectDay]
    recurrence: list[Recurrence]
    volume: list[Volume]
    review_backlog: int
    ai_human_agreement: Agreement


class DatabaseStatus(BaseModel):
    status: Literal["ready"]
    revision: str


class StorageStatus(BaseModel):
    status: Literal["ready"]


class ModelStatus(BaseModel):
    status: Literal["ready", "not_ready"]
    bundle_id: Hash | None
    error: str | None
    research_only: Literal[True] = True
    deployment_eligible: Literal[False] = False
    redistribution_verified: Literal[False] | None


class SystemInfo(BaseModel):
    app_version: str
    database: DatabaseStatus
    storage: StorageStatus
    model: ModelStatus
    limits: dict[str, int | float]
    timezone: str
