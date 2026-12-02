"""Explicit SQLite snapshots, bounded writes, and exclusive root ownership."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from sqlalchemy import URL, create_engine, event, inspect, update
from sqlalchemy.engine import Connection, Engine

from ...pipeline.store import _try_lock
from ..db_error import DatabaseError
from ..settings import AppSettings
from .models import metadata, submission


@contextmanager
def root_lock(settings: AppSettings) -> Iterator[None]:
    with (settings.root / "app.lock").open("a+b") as stream:
        if not _try_lock(stream):
            raise DatabaseError("This application root is already in use.")
        yield


def migration_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).with_name("migrations")).replace("%", "%%"))
    return config


class Database:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.engine: Engine = create_engine(URL.create("sqlite", database=str(settings.database)))

        zone = ZoneInfo(settings.timezone)

        def local_date(value):
            return datetime.fromisoformat(value).astimezone(zone).date().isoformat()

        @event.listens_for(self.engine, "connect")
        def configure(connection, _):
            connection.isolation_level = None
            connection.create_function("ict_local_date", 1, local_date, deterministic=True)
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")

        @event.listens_for(self.engine, "begin")
        def begin(connection):
            mode = " IMMEDIATE" if connection.get_execution_options().get("ict_write") else ""
            connection.exec_driver_sql("BEGIN" + mode)

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[Connection]:
        with self.engine.connect().execution_options(ict_write=write) as connection:
            with connection.begin():
                yield connection

    def revisions(self) -> tuple[str | None, str]:
        head = ScriptDirectory.from_config(migration_config()).get_current_head()
        if not self.settings.database.is_file():
            return None, head
        with self.transaction() as conn:
            revision = MigrationContext.configure(conn).get_current_revision()
        return revision, head

    def upgrade(self) -> str:
        config = migration_config()
        with self.transaction(write=True) as conn:
            revision = MigrationContext.configure(conn).get_current_revision()
            if revision is None and set(inspect(conn).get_table_names()) - {"alembic_version"}:
                raise DatabaseError("This database contains an unversioned schema.")
            config.attributes["connection"] = conn
            try:
                command.upgrade(config, "head")
            except CommandError:
                raise DatabaseError("Alembic could not upgrade this revision. Check ict app db status.") from None
            return MigrationContext.configure(conn).get_current_revision()

    def ready(self) -> str:
        actual, head = self.revisions()
        if actual != head:
            raise DatabaseError("Application database revision differs from head. Run ict app db upgrade.")
        with self.transaction() as conn:
            if set(metadata.tables) - set(inspect(conn).get_table_names()):
                raise DatabaseError("Application database is missing required tables.")
        return head

    def recover(self, now: str) -> None:
        with self.transaction(write=True) as conn:
            conn.execute(update(submission).where(submission.c.state == "running").values(
                state="interrupted", updated_at=now))
