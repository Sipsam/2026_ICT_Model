"""Workspace paths and shared artifact I/O."""

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from time import sleep
from uuid import UUID, uuid4

try:
    from ntpath import isreserved as _is_reserved
except ImportError:  # Python 3.11 and 3.12
    def _is_reserved(part: str) -> bool:
        return PureWindowsPath(part).is_reserved()


@dataclass(frozen=True)
class Workspace:
    root: Path

    def __post_init__(self) -> None:
        root = self.root.resolve()
        ancestor = next((path for path in (root, *root.parents) if path.exists()), root)
        if not ancestor.is_dir():
            raise ValueError("Workspace must be a directory.")
        object.__setattr__(self, "root", root)

    @staticmethod
    def relative_parts(relative: str) -> list[str]:
        parts = relative.split("/")
        if any(
            not part or part in {".", ".."} or part.endswith((".", " "))
            or not part.isprintable() or any(char in part for char in '\\:<>"|?*')
            or _is_reserved(part)
            for part in parts
        ):
            raise ValueError("Use a portable Workspace-relative path.")
        return parts

    def path(self, relative: str, *, writable: bool = False) -> Path:
        parts = self.relative_parts(relative)
        target = self.root
        for part in parts:
            target /= part
            try:
                linked = is_link(target.lstat())
            except FileNotFoundError:
                continue
            if linked:
                raise ValueError("Workspace paths must not traverse links or junctions.")
        target = target.resolve()
        if not target.is_relative_to(self.root):
            raise ValueError("Path must stay inside the Workspace.")
        if writable:
            root_parts = tuple(part.casefold() for part in self.root.parts)
            folded = tuple(part.casefold() for part in target.relative_to(self.root).parts)
            for protected in (("data", "raw"), ("data", "extracted"), ("outputs", "final")):
                size = min(len(folded), len(protected))
                if folded[:size] == protected[:size] or protected in zip(root_parts, root_parts[1:]):
                    raise ValueError("Write path overlaps a protected Workspace directory.")
        return target


def new_run_id() -> str:
    return str(uuid4())


def validate_run_id(value: str) -> str:
    try:
        identity = UUID(value)
    except ValueError:
        raise ValueError("Run ID must be a canonical UUIDv4.") from None
    if identity.version != 4 or str(identity) != value:
        raise ValueError("Run ID must be a canonical UUIDv4.")
    return value


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


class FingerprintError(OSError):
    """A file tree is unreadable, changing, or contains unsupported entries."""


def digest_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint_path(path: Path) -> str:
    digest = hashlib.sha256()

    def visit(entry: Path, relative: str) -> None:
        before = entry.lstat()
        if is_link(before):
            raise FingerprintError
        if stat.S_ISDIR(before.st_mode):
            digest.update(json.dumps(["directory", relative]).encode())
            for child in sorted(entry.iterdir(), key=lambda p: p.name):
                visit(child, f"{relative}/{child.name}")
        elif stat.S_ISREG(before.st_mode):
            with entry.open("rb") as stream:
                content = hashlib.file_digest(stream, "sha256").hexdigest()
            digest.update(json.dumps(["file", relative, content]).encode())
        else:
            raise FingerprintError
        after = entry.lstat()
        if (
            before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns
        ) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise FingerprintError

    try:
        visit(path, ".")
    except (OSError, ValueError, RecursionError):
        raise FingerprintError from None
    return digest.hexdigest()


def json_artifact_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(payload, indent=2, allow_nan=False).encode() + b"\n"


def atomic_write_json(target: Path, payload: dict[str, object]) -> None:
    """Atomically replace a validated target. Callers serialize competing writers."""
    with NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_artifact_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            # On Windows a concurrent reader can briefly deny replacement.
            for retry in range(5):
                try:
                    temporary.replace(target)
                    break
                except PermissionError:
                    if os.name != "nt" or retry == 4:
                        raise
                    sleep(0.02 * (retry + 1))
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
