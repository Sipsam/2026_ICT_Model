"""Atomic writes and verified reads in the private app workspace."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..api.errors import APIError
from ..workspace import Workspace


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Storage:
    def __init__(self, root: Path):
        self.workspace = Workspace(root)

    def path(self, key: str, kind: str) -> Path:
        image_key = r"images/[a-f0-9]{64}\.(?:jpg|png)"
        staging_key = r"staging/[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}\.(?:csv|xlsx)"
        pattern = {"images": image_key, "staging": staging_key}[kind]
        if not re.fullmatch(pattern, key):
            raise ValueError("Invalid storage key.")
        return self.workspace.path(key, writable=True)

    def image_inventory(self) -> set[str]:
        directory = self.workspace.path("images")
        result = set()
        for file in directory.iterdir():
            try:
                key = "images/" + file.name
                if self.path(key, "images").is_file():
                    result.add(key)
            except ValueError:
                continue
        return result

    def publish(self, key: str, kind: str, data: bytes) -> None:
        path = self.path(key, kind)
        if path.exists():
            self.read(key, kind, checksum(data), len(data))
            return
        with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temporary.replace(path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)

    def read(self, key: str, kind: str, digest: str, size_limit: int) -> bytes:
        try:
            with self.path(key, kind).open("rb") as stream:
                result = stream.read(size_limit + 1)
        except (ValueError, OSError):
            raise APIError("inspection_image_unavailable" if kind == "images" else "storage_unavailable") from None
        if len(result) > size_limit or checksum(result) != digest:
            raise APIError("storage_unavailable")
        return result
