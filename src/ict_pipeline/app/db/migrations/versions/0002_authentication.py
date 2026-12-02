"""Add authentication and nullable attribution without rewriting historical records."""

from alembic import op

revision = "0002_authentication"
down_revision = "0001_inspection"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.exec_driver_sql("""CREATE TABLE app_user (
    id VARCHAR(36) NOT NULL,
    username VARCHAR(32) NOT NULL,
    display_name VARCHAR(128) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    status VARCHAR(8) NOT NULL,
    role VARCHAR(8),
    created_at VARCHAR(27) NOT NULL,
    updated_at VARCHAR(27) NOT NULL,
    approved_at VARCHAR(27),
    approved_by VARCHAR(36),
    last_login_at VARCHAR(27),
    password_changed_at VARCHAR(27) NOT NULL,
    password_reset_required BOOLEAN DEFAULT '0' NOT NULL,
    CONSTRAINT pk_app_user PRIMARY KEY (id),
    CONSTRAINT ck_app_user_status CHECK (status IN ('pending','active','rejected','disabled')),
    CONSTRAINT ck_app_user_role CHECK (role IN ('admin','reviewer','operator','viewer')),
    CONSTRAINT ck_app_user_assignment CHECK ((role IS NOT NULL) = (status IN ('active','disabled'))),
    CONSTRAINT ck_app_user_username CHECK (length(username) BETWEEN 3 AND 32 AND username NOT GLOB '*[^a-z0-9._-]*'),
    CONSTRAINT uq_app_user_username UNIQUE (username),
    CONSTRAINT fk_app_user_approved_by_app_user FOREIGN KEY(approved_by) REFERENCES app_user (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""CREATE TABLE app_session (
    token_hash VARCHAR(64) NOT NULL,
    user_id VARCHAR(36) NOT NULL,
    csrf_hash VARCHAR(64) NOT NULL,
    created_at INTEGER NOT NULL,
    last_activity INTEGER NOT NULL,
    absolute_expiry INTEGER NOT NULL,
    idle_expiry INTEGER NOT NULL,
    revoked_at INTEGER,
    CONSTRAINT pk_app_session PRIMARY KEY (token_hash),
    CONSTRAINT fk_app_session_user_id_app_user FOREIGN KEY(user_id) REFERENCES app_user (id) ON DELETE RESTRICT
)""")
    conn.exec_driver_sql("""ALTER TABLE inspection_submission ADD COLUMN submitted_by VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE import_job ADD COLUMN uploaded_by VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE import_job ADD COLUMN committed_by VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE inspection ADD COLUMN created_by VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE human_review ADD COLUMN reviewer_user_id VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE human_review ADD COLUMN previous_revision INTEGER""")
    conn.exec_driver_sql("""ALTER TABLE audit_event ADD COLUMN actor_user_id VARCHAR(36) REFERENCES app_user(id)""")
    conn.exec_driver_sql("""ALTER TABLE audit_event ADD COLUMN actor_role VARCHAR(8)""")
    conn.exec_driver_sql("""ALTER TABLE audit_event ADD COLUMN outcome VARCHAR(16)""")
    conn.exec_driver_sql("""CREATE INDEX ix_app_user_status_role ON app_user (status, role)""")
    conn.exec_driver_sql("""CREATE INDEX ix_app_session_absolute_expiry ON app_session (absolute_expiry)""")
    conn.exec_driver_sql("""CREATE INDEX ix_app_session_idle_expiry ON app_session (idle_expiry)""")
    conn.exec_driver_sql("""CREATE INDEX ix_app_session_user_id ON app_session (user_id)""")
    conn.exec_driver_sql("""CREATE INDEX ix_audit_event_actor ON audit_event (actor_user_id, created_at, id)""")
    conn.exec_driver_sql("""CREATE INDEX ix_audit_event_time ON audit_event (created_at, id)""")


def downgrade() -> None:
    raise NotImplementedError("Use the backed-up pre-migration release or a forward fix.")
