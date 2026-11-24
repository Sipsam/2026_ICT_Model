"""Per-run locking, atomic state snapshots, and artifact fingerprints."""

import errno
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep
from typing import Annotated, BinaryIO, Literal

from pydantic import BaseModel, Field, ValidationError

from ..config.settings import Credentials
from ..workspace import FingerprintError as FingerprintError
from ..workspace import atomic_write_json
from ..workspace import digest_json as digest_json
from ..workspace import fingerprint_path as fingerprint_path
from ..workspace import is_link as _is_link
from .model import PipelineError, valid_id

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


AttemptId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Status = Literal["running", "completed", "failed", "interrupted"]


class StageRecord(BaseModel):
    status: Status
    attempt: AttemptId
    started_at: str
    finished_at: str | None = None
    elapsed_seconds: float | None = None
    fingerprint: Fingerprint | None = None
    config_fingerprint: Fingerprint | None = None
    output_fingerprint: Fingerprint | None = None
    error: str | None = None
    input_fingerprints: dict[str, Fingerprint] = Field(default_factory=dict)


class RunState(BaseModel):
    schema_version: Literal[1] = 1
    run_id: str
    created_at: str
    updated_at: str
    status: Status = "running"
    selection: list[str]
    pending_force: list[str]
    recovery_generations: dict[str, AttemptId] = Field(default_factory=dict)
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    configuration: dict[str, object] = Field(default_factory=dict)
    runtime: dict[str, object] = Field(default_factory=dict)
    failure_reason: str | None = None


def _try_lock(stream: BinaryIO) -> bool:
    try:
        stream.seek(0)
        if os.name == "nt":
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            return False
        raise
    return True


def _reject_link(path: Path) -> None:
    try:
        linked = _is_link(path.lstat())
    except FileNotFoundError:
        return
    if linked:
        raise PipelineError("Run storage contains a symbolic link or junction. Use a regular run directory.")


class RunStore:
    def __init__(self, runs_dir: Path, run_id: str, credentials: Credentials | None = None) -> None:
        if not valid_id(run_id):
            raise PipelineError("Run IDs use up to 64 lowercase letters, digits, underscores, or hyphens.")
        self.run_id = run_id
        self.directory = runs_dir / run_id
        self.state_path = self.directory / "state.json"
        self.lock_path = self.directory / "run.lock"
        self.credentials = credentials or Credentials()
        _reject_link(runs_dir)
        _reject_link(self.directory)

    @contextmanager
    def lock(self, *, wait_seconds: float = 0) -> Iterator[BinaryIO]:
        self.directory.mkdir(parents=True, exist_ok=True)
        _reject_link(self.lock_path)
        # Leave the lock file in place. The OS releases the lock when the
        # descriptor closes, including when the owning process is killed.
        with self.lock_path.open("a+b") as stream:
            deadline = monotonic() + wait_seconds
            while not _try_lock(stream):
                if monotonic() >= deadline:
                    raise PipelineError(f"Run {self.run_id} is active. Inspect it with ict status.")
                sleep(0.02)
            yield stream

    def read(self) -> RunState | None:
        _reject_link(self.state_path)
        try:
            raw = self.state_path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            state = RunState.model_validate_json(raw, strict=True)
            names = [*state.stages, *state.selection, *state.pending_force]
            if (
                state.run_id != self.run_id
                or any(not valid_id(name) for name in names)
                or not state.selection
                or not set(state.pending_force).issubset(state.selection)
            ):
                raise ValueError
        except (ValidationError, ValueError):
            raise PipelineError("Run state is invalid. Restore a valid state.json or start a new run.") from None
        return state

    @contextmanager
    def inspect(self) -> Iterator[bool]:
        """Expose writer activity while a reader takes a state snapshot."""
        _reject_link(self.lock_path)
        try:
            stream = self.lock_path.open("r+b")
        except FileNotFoundError:
            yield False
        else:
            with stream:
                yield not _try_lock(stream)

    def status(self) -> RunState | None:
        with self.inspect() as active:
            state = self.read()
        if state is not None and not active:
            mark_interrupted(state)
        return state

    def save(self, state: RunState) -> None:
        state.updated_at = timestamp()
        payload = state.model_dump(mode="json")
        for key in ("configuration", "runtime", "failure_reason"):
            payload[key] = self.credentials.redact(payload[key])
        for stage in payload["stages"].values():
            stage["error"] = self.credentials.redact(stage["error"])
        self.write_json(self.state_path.name, payload)

    def write_json(self, name: str, payload: dict[str, object]) -> None:
        target = self.directory / name
        _reject_link(target)
        atomic_write_json(target, payload)

    def log(self, event: dict[str, object]) -> None:
        path = self.directory / "events.jsonl"
        _reject_link(path)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(self.credentials.redact(event), allow_nan=False) + "\n")

    def artifact_dir(self, name: str, attempt: str) -> Path:
        return self._attempt_dir("artifacts", name, attempt)

    def working_dir(self, name: str, attempt: str) -> Path:
        return self._attempt_dir("work", name, attempt)

    def recovery_dir(self, name: str, generation: str) -> Path:
        directory = self._attempt_dir("recovery", name, generation)
        _reject_link(directory)
        return directory

    def _attempt_dir(self, kind: str, name: str, attempt: str) -> Path:
        parent = self.directory / kind
        _reject_link(parent)
        _reject_link(parent / name)
        return parent / name / attempt


def mark_interrupted(state: RunState) -> None:
    if state.status == "running":
        state.status = "interrupted"
        state.failure_reason = "Execution stopped before recording a final status."
    for record in state.stages.values():
        if record.status == "running":
            record.status = "interrupted"
            record.error = "Execution stopped before committing the stage. Resume to retry it."
