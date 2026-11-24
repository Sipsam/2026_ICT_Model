"""Publish and verify immutable tensor-only training checkpoints."""

import hashlib
import os
import pickle
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import torch

from ..training_storage import commit_checkpoint, guard_training_write
from ..workspace import Workspace
from .contracts import TrainingError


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


def _verify(stream: BinaryIO, record: dict, artifact_kind: str = "Classification") -> None:
    if os.fstat(stream.fileno()).st_size != record["bytes"] or (
        hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]
    ):
        raise TrainingError(f"{artifact_kind} checkpoint fingerprint mismatch.")
    stream.seek(0)


def _path(run: Path, record: dict) -> Path:
    epoch = record["epoch"]
    if type(epoch) is not int or epoch < 1 or record["path"] != f"checkpoints/epoch-{epoch:06d}.pt":
        raise ValueError
    return Workspace(run).path(record["path"])


def load_verified(
    run: Path, record: dict, format_name: str, contract: str, *, artifact_kind: str = "Classification",
) -> dict:
    try:
        if type(contract) is not str or len(contract) != 64:
            raise ValueError
        with _path(run, record).open("rb") as stream:
            _verify(stream, record, artifact_kind)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict) or payload["format"] != format_name or payload["contract"] != contract
            or payload["epoch"] != record["epoch"] or not isinstance(payload["model"], dict)
        ):
            raise ValueError
        return payload
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError):
        raise TrainingError(f"{artifact_kind} checkpoint is unreadable or incompatible with its run.") from None


def copy_verified(source: Path, target: Path, record: dict, *, artifact_kind: str = "Classification") -> None:
    path = _path(source, record)
    with path.open("rb") as stream:
        _verify(stream, record, artifact_kind)
        copied = _write(target / record["path"], lambda output: copyfileobj(stream, output), record["bytes"])
    if copied["sha256"] != record["sha256"]:
        raise TrainingError(f"{artifact_kind} checkpoint changed during resume publication.")


def tensor_bytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(map(tensor_bytes, value.values()))
    if isinstance(value, (tuple, list)):
        return sum(map(tensor_bytes, value))
    return 0
