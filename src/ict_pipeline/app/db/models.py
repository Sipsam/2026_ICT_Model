"""Relational projections of the application records and their invariants."""

from sqlalchemy import (
    Boolean, CheckConstraint as Check, Column, Float, ForeignKey, Index, Integer, MetaData, String, Table, Text,
    UniqueConstraint,
)

metadata = MetaData(naming_convention={
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
})
DEFECTS = ("cold_solder", "misalignment", "short", "missing", "tombstone")


def id_key():
    return Column("id", String(36), primary_key=True)


def stamp(name, *, nullable=False):
    return Column(name, String(27), nullable=nullable)


def fk(name, target, *, nullable=False, primary_key=False, index=False, ondelete="RESTRICT"):
    return Column(name, String(36), ForeignKey(target + ".id", ondelete=ondelete),
                  nullable=nullable, primary_key=primary_key, index=index)


def catalog(name):
    return Table(
        name, metadata, id_key(),
        Column("code", String(64), unique=True, nullable=False),
        Column("name", String(128), nullable=False),
        Column("active", Boolean(create_constraint=True, name="active"), nullable=False),
        stamp("created_at"), stamp("updated_at"),
        Check("length(code) BETWEEN 1 AND 64 AND code NOT GLOB '*[^A-Z0-9._-]*'", name="code"),
        Check("length(trim(name)) BETWEEN 1 AND 128", name="name"),
    )



user = Table(
    "app_user", metadata, id_key(),
    Column("username", String(32), unique=True, nullable=False),
    Column("display_name", String(128), nullable=False),
    Column("password_hash", String(255), nullable=False),
    Column("status", String(8), nullable=False), Column("role", String(8)),
    stamp("created_at"), stamp("updated_at"), stamp("approved_at", nullable=True),
    fk("approved_by", "app_user", nullable=True),
    stamp("last_login_at", nullable=True), stamp("password_changed_at"),
    Column("password_reset_required", Boolean, nullable=False, server_default="0"),
    Check("status IN ('pending','active','rejected','disabled')", name="status"),
    Check("role IN ('admin','reviewer','operator','viewer')", name="role"),
    Check("(role IS NOT NULL) = (status IN ('active','disabled'))", name="assignment"),
    Check("length(username) BETWEEN 3 AND 32 AND username NOT GLOB '*[^a-z0-9._-]*'", name="username"),
)
Index("ix_app_user_status_role", user.c.status, user.c.role)

session = Table(
    "app_session", metadata,
    Column("token_hash", String(64), primary_key=True),
    fk("user_id", "app_user", index=True),
    Column("csrf_hash", String(64), nullable=False),
    Column("created_at", Integer, nullable=False),
    Column("last_activity", Integer, nullable=False),
    Column("absolute_expiry", Integer, nullable=False, index=True),
    Column("idle_expiry", Integer, nullable=False, index=True),
    Column("revoked_at", Integer),
)

product = catalog("product")
process = catalog("inspection_process")
submission = Table(
    "inspection_submission", metadata, id_key(),
    Column("idempotency_key", String(128), unique=True, nullable=False),
    Column("request_sha256", String(64), nullable=False),
    Column("state", String, nullable=False),
    Column("item_count", Integer, nullable=False),
    Column("completed_count", Integer, nullable=False),
    stamp("created_at"), stamp("updated_at"), Column("result_json", Text, nullable=False),
    fk("submitted_by", "app_user", nullable=True, ondelete=None),
    Check("state IN ('running','completed','interrupted')", name="state"),
    Check("item_count BETWEEN 1 AND 32 AND completed_count BETWEEN 0 AND item_count "
          "AND (state != 'completed' OR completed_count = item_count)", name="counts"),
)
job = Table(
    "import_job", metadata, id_key(),
    Column("idempotency_key", String(128), unique=True, nullable=False),
    Column("upload_sha256", String(64), nullable=False), Column("format", String, nullable=False),
    Column("storage_key", String, unique=True), Column("status", String, nullable=False),
    Column("source_namespace", String(128)), Column("mapping_json", Text), Column("plan_sha256", String(64)),
    stamp("created_at"), stamp("expires_at"), stamp("committed_at", nullable=True),
    Column("summary_json", Text), Column("sheets_json", Text, nullable=False),
    fk("uploaded_by", "app_user", nullable=True, ondelete=None), fk("committed_by", "app_user", nullable=True, ondelete=None),
    Check("format IN ('csv','xlsx')", name="format"),
    Check("status IN ('uploaded','previewed','committed','expired')", name="status"),
    Check("status NOT IN ('uploaded','previewed') OR storage_key IS NOT NULL", name="staged"),
    Check("status != 'committed' OR (committed_at IS NOT NULL AND summary_json IS NOT NULL "
          "AND plan_sha256 IS NOT NULL AND source_namespace IS NOT NULL)", name="commit"),
)
Index("ix_import_job_expiry", job.c.status, job.c.expires_at)

inspection = Table(
    "inspection", metadata, id_key(), fk("product_id", "product"), fk("process_id", "inspection_process"),
    stamp("inspected_at"), stamp("created_at"),
    Column("source_kind", String, nullable=False), Column("source_namespace", String(128)),
    Column("source_id", String(128)), Column("external_judgment", String),
    Column("external_defect_type", String),
    fk("import_job_id", "import_job", nullable=True, index=True),
    fk("submission_id", "inspection_submission", nullable=True),
    Column("submission_index", Integer), fk("created_by", "app_user", nullable=True, ondelete=None),
    UniqueConstraint("submission_id", "submission_index"),
    Check("(source_kind = 'direct_image' AND submission_id IS NOT NULL AND submission_index IS NOT NULL "
          "AND submission_index >= 0 AND import_job_id IS NULL AND source_namespace IS NULL "
          "AND external_judgment IS NULL AND external_defect_type IS NULL) OR "
          "(source_kind = 'spreadsheet' AND import_job_id IS NOT NULL AND source_namespace IS NOT NULL "
          "AND source_id IS NOT NULL AND external_judgment IS NOT NULL AND submission_id IS NULL "
          "AND submission_index IS NULL AND (external_judgment = 'defective' OR external_defect_type IS NULL) "
          "AND external_judgment IN ('normal','defective'))", name="source"),
    Check(f"external_defect_type IN {DEFECTS}", name="defect_type"),
)
Index("ix_inspection_time", inspection.c.inspected_at, inspection.c.id)
Index("ix_inspection_product_time", inspection.c.product_id, inspection.c.inspected_at, inspection.c.id)
Index("ix_inspection_process_time", inspection.c.process_id, inspection.c.inspected_at, inspection.c.id)
Index("uq_inspection_external_source", inspection.c.source_namespace, inspection.c.source_id, unique=True,
      sqlite_where=inspection.c.source_kind == "spreadsheet")

image = Table(
    "inspection_image", metadata, fk("inspection_id", "inspection", primary_key=True),
    Column("storage_key", String, nullable=False, index=True), Column("sha256", String(64), nullable=False),
    Column("original_filename", String(255)), Column("byte_size", Integer, nullable=False),
    Column("width", Integer, nullable=False), Column("height", Integer, nullable=False),
    Column("media_type", String, nullable=False),
    Check("byte_size > 0 AND width > 0 AND height > 0", name="size"),
    Check("media_type IN ('image/jpeg','image/png')", name="media_type"),
)
inference = Table(
    "model_inference", metadata, fk("inspection_id", "inspection", primary_key=True),
    Column("bundle_id", String(64), nullable=False), Column("request_id", String(256), nullable=False),
    Column("execution_status", String, nullable=False), Column("ai_judgment", String),
    Column("reason_codes_json", Text), Column("evidence_version", Integer), Column("evidence_json", Text),
    Column("error_code", String), stamp("started_at"), stamp("completed_at"), Column("elapsed_ms", Float, nullable=False),
    Check("elapsed_ms >= 0", name="elapsed"),
    Check("execution_status IN ('complete','incomplete','failed')", name="execution_status"),
    Check("ai_judgment IN ('normal','defective','review_required','inference_failed')", name="ai_judgment"),
    Check("(ai_judgment IS NOT NULL AND evidence_version IS NOT NULL AND evidence_version = 1 "
          "AND evidence_json IS NOT NULL AND reason_codes_json IS NOT NULL AND error_code IS NULL) OR "
          "(execution_status = 'failed' AND ai_judgment IS NULL AND evidence_version IS NULL "
          "AND evidence_json IS NULL AND reason_codes_json IS NOT NULL AND error_code IS NOT NULL)", name="evidence"),
)
Index("ix_model_inference_judgment", inference.c.ai_judgment, inference.c.inspection_id)
region = Table(
    "inspection_region", metadata,
    Column("inspection_id", String(36), ForeignKey("model_inference.inspection_id", ondelete="RESTRICT"),
           primary_key=True),
    Column("roi_id", String, primary_key=True),
    *(Column(name, Float, nullable=False) for name in ("x1", "y1", "x2", "y2")),
    Column("known_defect_type", String),
    Column("unknown_anomaly", Boolean(create_constraint=True, name="unknown_anomaly"), nullable=False),
    Check("x1 >= 0 AND y1 >= 0 AND x2 > x1 AND y2 > y1 AND x2 <= 25000000 AND y2 <= 25000000", name="area"),
    Check(f"known_defect_type IN {DEFECTS}", name="defect_type"),
)
Index("ix_inspection_region_type", region.c.known_defect_type, region.c.inspection_id)
review = Table(
    "human_review", metadata, fk("inspection_id", "inspection", primary_key=True),
    Column("revision", Integer, primary_key=True), Column("reviewer_id", String(128), nullable=False),
    Column("final_judgment", String, nullable=False), Column("final_defect_type", String),
    Column("note", Text, nullable=False), stamp("reviewed_at"),
    fk("reviewer_user_id", "app_user", nullable=True, ondelete=None), Column("previous_revision", Integer),
    Check("revision >= 1", name="revision"),
    Check("(final_judgment = 'normal' AND final_defect_type IS NULL) OR "
          "(final_judgment = 'defective' AND (final_defect_type IS NOT NULL OR length(trim(note)) > 0))",
          name="judgment"),
    Check(f"final_defect_type IN {DEFECTS}", name="defect_type"),
)
Index("ix_human_review_judgment", review.c.final_judgment, review.c.final_defect_type, review.c.inspection_id)
import_record = Table(
    "import_record", metadata, fk("job_id", "import_job", primary_key=True),
    Column("row_number", Integer, primary_key=True), Column("normalized_sha256", String(64)),
    fk("inspection_id", "inspection", index=True), Column("outcome", String, nullable=False),
    Column("error_code", String), Column("original_json", Text),
    Check("row_number >= 2 AND outcome IN ('imported','duplicate') AND normalized_sha256 IS NOT NULL "
          "AND error_code IS NULL AND original_json IS NOT NULL", name="outcome"),
)
audit = Table(
    "audit_event", metadata, id_key(), Column("actor_id", String(128), nullable=False),
    Column("action", String, nullable=False), Column("entity_kind", String, nullable=False),
    Column("entity_id", String(36), nullable=False), stamp("created_at"),
    Column("request_id", String(256), nullable=False), Column("details_json", Text, nullable=False),
    fk("actor_user_id", "app_user", nullable=True, ondelete=None), Column("actor_role", String(8)),
    Column("outcome", String(16)),
)
Index("ix_audit_event_entity", audit.c.entity_kind, audit.c.entity_id, audit.c.created_at)
Index("ix_audit_event_time", audit.c.created_at, audit.c.id)
Index("ix_audit_event_actor", audit.c.actor_user_id, audit.c.created_at, audit.c.id)
