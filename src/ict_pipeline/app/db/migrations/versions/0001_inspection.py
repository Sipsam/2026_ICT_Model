"""Create the local inspection database."""

from alembic import op

revision = "0001_inspection"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.exec_driver_sql("""CREATE TABLE audit_event (
    id VARCHAR(36) NOT NULL,
    actor_id VARCHAR(128) NOT NULL,
    action VARCHAR NOT NULL,
    entity_kind VARCHAR NOT NULL,
    entity_id VARCHAR(36) NOT NULL,
    created_at VARCHAR(27) NOT NULL,
    request_id VARCHAR(256) NOT NULL,
    details_json TEXT NOT NULL,
    CONSTRAINT pk_audit_event PRIMARY KEY (id)
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_audit_event_entity ON audit_event (entity_kind, entity_id, created_at)""")
    conn.exec_driver_sql("""CREATE TABLE import_job (
    id VARCHAR(36) NOT NULL,
    idempotency_key VARCHAR(128) NOT NULL,
    upload_sha256 VARCHAR(64) NOT NULL,
    format VARCHAR NOT NULL,
    storage_key VARCHAR,
    status VARCHAR NOT NULL,
    source_namespace VARCHAR(128),
    mapping_json TEXT,
    plan_sha256 VARCHAR(64),
    created_at VARCHAR(27) NOT NULL,
    expires_at VARCHAR(27) NOT NULL,
    committed_at VARCHAR(27),
    summary_json TEXT,
    sheets_json TEXT NOT NULL,
    CONSTRAINT pk_import_job PRIMARY KEY (id),
    CONSTRAINT ck_import_job_format CHECK (format IN ('csv','xlsx')),
    CONSTRAINT ck_import_job_status CHECK (status IN ('uploaded','previewed','committed','expired')),
    CONSTRAINT ck_import_job_staged CHECK (status NOT IN ('uploaded','previewed') OR storage_key IS NOT NULL),
    CONSTRAINT ck_import_job_commit CHECK (status != 'committed' OR (committed_at IS NOT NULL AND summary_json IS NOT NULL AND plan_sha256 IS NOT NULL AND source_namespace IS NOT NULL)),
    CONSTRAINT uq_import_job_idempotency_key UNIQUE (idempotency_key),
    CONSTRAINT uq_import_job_storage_key UNIQUE (storage_key)
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_import_job_expiry ON import_job (status, expires_at)""")
    conn.exec_driver_sql("""CREATE TABLE inspection_process (
    id VARCHAR(36) NOT NULL,
    code VARCHAR(64) NOT NULL,
    name VARCHAR(128) NOT NULL,
    active BOOLEAN NOT NULL,
    created_at VARCHAR(27) NOT NULL,
    updated_at VARCHAR(27) NOT NULL,
    CONSTRAINT pk_inspection_process PRIMARY KEY (id),
    CONSTRAINT ck_inspection_process_code CHECK (length(code) BETWEEN 1 AND 64 AND code NOT GLOB '*[^A-Z0-9._-]*'),
    CONSTRAINT ck_inspection_process_name CHECK (length(trim(name)) BETWEEN 1 AND 128),
    CONSTRAINT uq_inspection_process_code UNIQUE (code),
    CONSTRAINT ck_inspection_process_active CHECK (active IN (0, 1))
)""")
    conn.exec_driver_sql("""CREATE TABLE inspection_submission (
    id VARCHAR(36) NOT NULL,
    idempotency_key VARCHAR(128) NOT NULL,
    request_sha256 VARCHAR(64) NOT NULL,
    state VARCHAR NOT NULL,
    item_count INTEGER NOT NULL,
    completed_count INTEGER NOT NULL,
    created_at VARCHAR(27) NOT NULL,
    updated_at VARCHAR(27) NOT NULL,
    result_json TEXT NOT NULL,
    CONSTRAINT pk_inspection_submission PRIMARY KEY (id),
    CONSTRAINT ck_inspection_submission_state CHECK (state IN ('running','completed','interrupted')),
    CONSTRAINT ck_inspection_submission_counts CHECK (item_count BETWEEN 1 AND 32 AND completed_count BETWEEN 0 AND item_count AND (state != 'completed' OR completed_count = item_count)),
    CONSTRAINT uq_inspection_submission_idempotency_key UNIQUE (idempotency_key)
)""")
    conn.exec_driver_sql("""CREATE TABLE product (
    id VARCHAR(36) NOT NULL,
    code VARCHAR(64) NOT NULL,
    name VARCHAR(128) NOT NULL,
    active BOOLEAN NOT NULL,
    created_at VARCHAR(27) NOT NULL,
    updated_at VARCHAR(27) NOT NULL,
    CONSTRAINT pk_product PRIMARY KEY (id),
    CONSTRAINT ck_product_code CHECK (length(code) BETWEEN 1 AND 64 AND code NOT GLOB '*[^A-Z0-9._-]*'),
    CONSTRAINT ck_product_name CHECK (length(trim(name)) BETWEEN 1 AND 128),
    CONSTRAINT uq_product_code UNIQUE (code),
    CONSTRAINT ck_product_active CHECK (active IN (0, 1))
)""")
    conn.exec_driver_sql("""CREATE TABLE inspection (
    id VARCHAR(36) NOT NULL,
    product_id VARCHAR(36) NOT NULL,
    process_id VARCHAR(36) NOT NULL,
    inspected_at VARCHAR(27) NOT NULL,
    created_at VARCHAR(27) NOT NULL,
    source_kind VARCHAR NOT NULL,
    source_namespace VARCHAR(128),
    source_id VARCHAR(128),
    external_judgment VARCHAR,
    external_defect_type VARCHAR,
    import_job_id VARCHAR(36),
    submission_id VARCHAR(36),
    submission_index INTEGER,
    CONSTRAINT pk_inspection PRIMARY KEY (id),
    CONSTRAINT uq_inspection_submission_id UNIQUE (submission_id, submission_index),
    CONSTRAINT ck_inspection_source CHECK ((source_kind = 'direct_image' AND submission_id IS NOT NULL AND submission_index IS NOT NULL AND submission_index >= 0 AND import_job_id IS NULL AND source_namespace IS NULL AND external_judgment IS NULL AND external_defect_type IS NULL) OR (source_kind = 'spreadsheet' AND import_job_id IS NOT NULL AND source_namespace IS NOT NULL AND source_id IS NOT NULL AND external_judgment IS NOT NULL AND submission_id IS NULL AND submission_index IS NULL AND (external_judgment = 'defective' OR external_defect_type IS NULL) AND external_judgment IN ('normal','defective'))),
    CONSTRAINT ck_inspection_defect_type CHECK (external_defect_type IN ('cold_solder', 'misalignment', 'short', 'missing', 'tombstone')),
    CONSTRAINT fk_inspection_product_id_product FOREIGN KEY(product_id) REFERENCES product (id) ON DELETE RESTRICT,
    CONSTRAINT fk_inspection_process_id_inspection_process FOREIGN KEY(process_id) REFERENCES inspection_process (id) ON DELETE RESTRICT,
    CONSTRAINT fk_inspection_import_job_id_import_job FOREIGN KEY(import_job_id) REFERENCES import_job (id) ON DELETE RESTRICT,
    CONSTRAINT fk_inspection_submission_id_inspection_submission FOREIGN KEY(submission_id) REFERENCES inspection_submission (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_import_job_id ON inspection (import_job_id)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_process_time ON inspection (process_id, inspected_at, id)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_product_time ON inspection (product_id, inspected_at, id)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_time ON inspection (inspected_at, id)""")
    conn.exec_driver_sql("""CREATE UNIQUE INDEX uq_inspection_external_source ON inspection (source_namespace, source_id) WHERE source_kind = 'spreadsheet'""")
    conn.exec_driver_sql("""CREATE TABLE human_review (
    inspection_id VARCHAR(36) NOT NULL,
    revision INTEGER NOT NULL,
    reviewer_id VARCHAR(128) NOT NULL,
    final_judgment VARCHAR NOT NULL,
    final_defect_type VARCHAR,
    note TEXT NOT NULL,
    reviewed_at VARCHAR(27) NOT NULL,
    CONSTRAINT pk_human_review PRIMARY KEY (inspection_id, revision),
    CONSTRAINT ck_human_review_revision CHECK (revision >= 1),
    CONSTRAINT ck_human_review_judgment CHECK ((final_judgment = 'normal' AND final_defect_type IS NULL) OR (final_judgment = 'defective' AND (final_defect_type IS NOT NULL OR length(trim(note)) > 0))),
    CONSTRAINT ck_human_review_defect_type CHECK (final_defect_type IN ('cold_solder', 'misalignment', 'short', 'missing', 'tombstone')),
    CONSTRAINT fk_human_review_inspection_id_inspection FOREIGN KEY(inspection_id) REFERENCES inspection (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_human_review_judgment ON human_review (final_judgment, final_defect_type, inspection_id)""")
    conn.exec_driver_sql("""CREATE TABLE import_record (
    job_id VARCHAR(36) NOT NULL,
    row_number INTEGER NOT NULL,
    normalized_sha256 VARCHAR(64),
    inspection_id VARCHAR(36) NOT NULL,
    outcome VARCHAR NOT NULL,
    error_code VARCHAR,
    original_json TEXT,
    CONSTRAINT pk_import_record PRIMARY KEY (job_id, row_number),
    CONSTRAINT ck_import_record_outcome CHECK (row_number >= 2 AND outcome IN ('imported','duplicate') AND normalized_sha256 IS NOT NULL AND error_code IS NULL AND original_json IS NOT NULL),
    CONSTRAINT fk_import_record_job_id_import_job FOREIGN KEY(job_id) REFERENCES import_job (id) ON DELETE RESTRICT,
    CONSTRAINT fk_import_record_inspection_id_inspection FOREIGN KEY(inspection_id) REFERENCES inspection (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_import_record_inspection_id ON import_record (inspection_id)""")
    conn.exec_driver_sql("""CREATE TABLE inspection_image (
    inspection_id VARCHAR(36) NOT NULL,
    storage_key VARCHAR NOT NULL,
    sha256 VARCHAR(64) NOT NULL,
    original_filename VARCHAR(255),
    byte_size INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    media_type VARCHAR NOT NULL,
    CONSTRAINT pk_inspection_image PRIMARY KEY (inspection_id),
    CONSTRAINT ck_inspection_image_size CHECK (byte_size > 0 AND width > 0 AND height > 0),
    CONSTRAINT ck_inspection_image_media_type CHECK (media_type IN ('image/jpeg','image/png')),
    CONSTRAINT fk_inspection_image_inspection_id_inspection FOREIGN KEY(inspection_id) REFERENCES inspection (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_image_storage_key ON inspection_image (storage_key)""")
    conn.exec_driver_sql("""CREATE TABLE model_inference (
    inspection_id VARCHAR(36) NOT NULL,
    bundle_id VARCHAR(64) NOT NULL,
    request_id VARCHAR(256) NOT NULL,
    execution_status VARCHAR NOT NULL,
    ai_judgment VARCHAR,
    reason_codes_json TEXT,
    evidence_version INTEGER,
    evidence_json TEXT,
    error_code VARCHAR,
    started_at VARCHAR(27) NOT NULL,
    completed_at VARCHAR(27) NOT NULL,
    elapsed_ms FLOAT NOT NULL,
    CONSTRAINT ck_model_inference_elapsed CHECK (elapsed_ms >= 0),
    CONSTRAINT pk_model_inference PRIMARY KEY (inspection_id),
    CONSTRAINT ck_model_inference_execution_status CHECK (execution_status IN ('complete','incomplete','failed')),
    CONSTRAINT ck_model_inference_ai_judgment CHECK (ai_judgment IN ('normal','defective','review_required','inference_failed')),
    CONSTRAINT ck_model_inference_evidence CHECK ((ai_judgment IS NOT NULL AND evidence_version IS NOT NULL AND evidence_version = 1 AND evidence_json IS NOT NULL AND reason_codes_json IS NOT NULL AND error_code IS NULL) OR (execution_status = 'failed' AND ai_judgment IS NULL AND evidence_version IS NULL AND evidence_json IS NULL AND reason_codes_json IS NOT NULL AND error_code IS NOT NULL)),
    CONSTRAINT fk_model_inference_inspection_id_inspection FOREIGN KEY(inspection_id) REFERENCES inspection (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_model_inference_judgment ON model_inference (ai_judgment, inspection_id)""")
    conn.exec_driver_sql("""CREATE TABLE inspection_region (
    inspection_id VARCHAR(36) NOT NULL,
    roi_id VARCHAR NOT NULL,
    x1 FLOAT NOT NULL,
    y1 FLOAT NOT NULL,
    x2 FLOAT NOT NULL,
    y2 FLOAT NOT NULL,
    known_defect_type VARCHAR,
    unknown_anomaly BOOLEAN NOT NULL,
    CONSTRAINT pk_inspection_region PRIMARY KEY (inspection_id, roi_id),
    CONSTRAINT ck_inspection_region_area CHECK (x1 >= 0 AND y1 >= 0 AND x2 > x1 AND y2 > y1 AND x2 <= 25000000 AND y2 <= 25000000),
    CONSTRAINT ck_inspection_region_defect_type CHECK (known_defect_type IN ('cold_solder', 'misalignment', 'short', 'missing', 'tombstone')),
    CONSTRAINT fk_inspection_region_inspection_id_model_inference FOREIGN KEY(inspection_id) REFERENCES model_inference (inspection_id) ON DELETE RESTRICT,
    CONSTRAINT ck_inspection_region_unknown_anomaly CHECK (unknown_anomaly IN (0, 1))
)""")
    conn.exec_driver_sql("""CREATE INDEX ix_inspection_region_type ON inspection_region (known_defect_type, inspection_id)""")
    conn.exec_driver_sql("""CREATE TRIGGER model_inference_no_update BEFORE UPDATE ON model_inference
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER model_inference_no_delete BEFORE DELETE ON model_inference
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER inspection_region_no_update BEFORE UPDATE ON inspection_region
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER inspection_region_no_delete BEFORE DELETE ON inspection_region
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER human_review_no_update BEFORE UPDATE ON human_review
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER human_review_no_delete BEFORE DELETE ON human_review
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER import_record_no_update BEFORE UPDATE ON import_record
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER import_record_no_delete BEFORE DELETE ON import_record
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER audit_event_no_update BEFORE UPDATE ON audit_event
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER audit_event_no_delete BEFORE DELETE ON audit_event
BEGIN SELECT RAISE(ABORT, 'Append-only application record'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER inspection_region_bounds BEFORE INSERT ON inspection_region
WHEN NOT EXISTS (SELECT 1 FROM inspection_image WHERE inspection_id = NEW.inspection_id
                 AND NEW.x2 <= width AND NEW.y2 <= height)
BEGIN SELECT RAISE(ABORT, 'Region exceeds image bounds'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER inspection_image_immutable BEFORE UPDATE ON inspection_image
BEGIN SELECT RAISE(ABORT, 'Inspection image descriptor is immutable'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER direct_inference_only BEFORE INSERT ON model_inference
WHEN NOT EXISTS (SELECT 1 FROM inspection JOIN inspection_image ON inspection.id = inspection_image.inspection_id
                 WHERE inspection.id = NEW.inspection_id AND source_kind = 'direct_image')
BEGIN SELECT RAISE(ABORT, 'Inference requires a direct inspection image'); END""")

    conn.exec_driver_sql("""CREATE TRIGGER inspection_image_no_delete BEFORE DELETE ON inspection_image
BEGIN SELECT RAISE(ABORT, 'Inspection image descriptor is immutable'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER inspection_no_update BEFORE UPDATE ON inspection
BEGIN SELECT RAISE(ABORT, 'Inspection source record is immutable'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER product_code_immutable BEFORE UPDATE OF code ON product
WHEN OLD.code != NEW.code BEGIN SELECT RAISE(ABORT, 'Product code is immutable'); END""")
    conn.exec_driver_sql("""CREATE TRIGGER process_code_immutable BEFORE UPDATE OF code ON inspection_process
WHEN OLD.code != NEW.code BEGIN SELECT RAISE(ABORT, 'Process code is immutable'); END""")


def downgrade() -> None:
    raise RuntimeError("Restore a verified pre-migration backup to roll back this revision.")
