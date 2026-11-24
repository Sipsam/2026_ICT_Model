"""Publish immutable epoch checkpoints and verify them before tensor-only loading."""

import hashlib
import json
import os
import pickle
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import torch

from ...pipeline.store import RunStore
from ...training_storage import commit_checkpoint, guard_training_write
from ...workspace import Workspace, validate_run_id
from ..contracts import TrainingError
from ..registry import REGISTRY, ClassificationBackend, ClassificationModel


def backend_for(name: ClassificationModel) -> ClassificationBackend:
    backend = REGISTRY[name]
    assert isinstance(backend, ClassificationBackend)
    return backend


def model_record(name: ClassificationModel, backend: ClassificationBackend, libraries: dict[str, str]) -> dict:
    return {
        "id": str(name), "family": backend.family, "architecture": backend.architecture, "scale": backend.scale,
        "backend": backend.library, "backend_version": libraries[backend.library], "weight_id": backend.weight_id,
        "pooling": "class_token" if name == ClassificationModel.DINOV3 else "global_average",
    }


def _write(target: Path, writer, size_hint: int) -> dict:
    guard_training_write(target.parent, size_hint)
    with NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            size = stream.tell()
            stream.seek(0)
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.close()
            commit_checkpoint(temp, target, ())
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return {"path": target.relative_to(target.parent.parent).as_posix(), "sha256": fingerprint, "bytes": size}


def publish(folder: Path, payload: dict, size_hint: int) -> dict:
    epoch = payload["epoch"]
    target = folder / f"epoch-{epoch:06d}.pt"
    return {**_write(target, lambda stream: torch.save(payload, stream), size_hint), "epoch": epoch}


def read_run(run: Path) -> dict:
    try:
        run = run.absolute()
        validate_run_id(run.name)
        store = RunStore(run.parent, run.name)
        with store.inspect() as active:
            if active:
                raise TrainingError("The source classification run is active.")
            metadata = json.loads(Workspace(run).path("run.json").read_bytes())
        if (
            metadata["schema_version"] != 1 or metadata["run_id"] != run.name
            or metadata["checkpoint_format"] != backend_for(ClassificationModel(metadata["model"]["id"])).checkpoint_format
        ):
            raise ValueError
        return metadata
    except (OSError, ValueError, TypeError, KeyError):
        raise TrainingError("Invalid or unreadable classification run metadata.") from None


def _verify(stream: BinaryIO, record: dict) -> None:
    if os.fstat(stream.fileno()).st_size != record["bytes"] or (
        hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]
    ):
        raise TrainingError("Classification checkpoint fingerprint mismatch.")
    stream.seek(0)


def _path(run: Path, record: dict) -> Path:
    epoch = record["epoch"]
    if type(epoch) is not int or epoch < 1 or record["path"] != f"checkpoints/epoch-{epoch:06d}.pt":
        raise ValueError
    return Workspace(run).path(record["path"])


def load_verified(run: Path, record: dict, format_name: str, contract: str) -> dict:
    try:
        if type(contract) is not str or len(contract) != 64:
            raise ValueError
        with _path(run, record).open("rb") as stream:
            _verify(stream, record)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict) or payload["format"] != format_name or payload["contract"] != contract
            or payload["epoch"] != record["epoch"] or not isinstance(payload["model"], dict)
        ):
            raise ValueError
        return payload
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError):
        raise TrainingError("Classification checkpoint is unreadable or incompatible with its run.") from None


def copy_verified(source: Path, target: Path, record: dict) -> None:
    path = _path(source, record)
    with path.open("rb") as stream:
        _verify(stream, record)
        copied = _write(target / record["path"], lambda output: copyfileobj(stream, output), record["bytes"])
    if copied["sha256"] != record["sha256"]:
        raise TrainingError("Classification checkpoint changed during resume publication.")
