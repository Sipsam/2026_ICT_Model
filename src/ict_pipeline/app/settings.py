"""Configuration for the single-user, local application."""

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..workspace import Workspace, is_link


class AppSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    root: Path
    actor: str = Field(default="local-operator", min_length=1, max_length=128)
    timezone: str = "Asia/Seoul"
    page_size: int = Field(default=50, ge=1, le=100)
    import_bytes: int = Field(default=10 * 1024**2, ge=1024, le=10 * 1024**2)
    import_rows: int = Field(default=10_000, ge=1, le=10_000)
    export_rows: int = Field(default=50_000, ge=1, le=50_000)
    upload_timeout_seconds: float = Field(default=15.0, gt=0, le=120)

    @field_validator("root")
    @classmethod
    def external_root(cls, path: Path) -> Path:
        if not path.is_absolute():
            raise ValueError("Use an absolute application root.")
        path = path.resolve()
        Workspace(path).path("db/inspection.sqlite3", writable=True)
        # Detect a source checkout even when invoked from another directory.
        if any((parent / ".git").exists() for parent in (path, *path.parents)):
            raise ValueError("Use an application root outside the Git checkout.")
        return path

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, name: str) -> str:
        try:
            ZoneInfo(name)
        except (KeyError, ValueError):
            raise ValueError("Use an IANA timezone.") from None
        return name

    @field_validator("actor")
    @classmethod
    def valid_actor(cls, value: str) -> str:
        if not value.isprintable() or not value.strip():
            raise ValueError("Use a printable local operator label.")
        return value.strip()

    @classmethod
    def load(cls, root: Path) -> "AppSettings":
        names = {"actor": "OPERATOR", "timezone": "TIMEZONE", "page_size": "PAGE_SIZE",
                 "import_bytes": "IMPORT_BYTES", "import_rows": "IMPORT_ROWS",
                 "export_rows": "EXPORT_ROWS", "upload_timeout_seconds": "IMPORT_TIMEOUT_SECONDS"}
        overrides = {field: value for field, suffix in names.items()
                     if (value := os.getenv(f"ICT_APP_{suffix}")) is not None}
        return cls.model_validate({"root": root, **overrides})

    @property
    def max_request_bytes(self) -> int:
        return self.import_bytes

    @property
    def database(self) -> Path:
        return self.root / "db" / "inspection.sqlite3"

    def ensure_layout(self, model_root: Path | None = None) -> None:
        if model_root is not None:
            model_root = model_root.resolve()
            if self.root.is_relative_to(model_root) or model_root.is_relative_to(self.root):
                raise ValueError("Use separate application and model roots.")
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("db", "images", "staging"):
            path = self.root / name
            reject_link(path)
            path.mkdir(exist_ok=True)
        self.verify_storage_paths()

    def verify_storage_paths(self) -> None:
        for path in (self.root / "db", self.database, self.root / "app.lock",
                     self.database.with_suffix(".sqlite3-wal"), self.database.with_suffix(".sqlite3-shm"),
                     self.database.with_suffix(".sqlite3-journal")):
            reject_link(path)


def reject_link(path: Path) -> None:
    try:
        linked = is_link(path.lstat())
    except FileNotFoundError:
        return
    if linked:
        raise OSError("Application storage contains a link.")
