"""Published source metadata and immutable Workspace asset staging."""

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from functools import cache
from importlib.resources import files
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from ..data.preprocessing.common import raw_file_sha256
from ..training_storage import guard_training_write
from ..workspace import Workspace, atomic_write_json, fingerprint_path
from .contracts import TrainingError

ASSET_ROOT = "weights/ict-v2"


@cache
def assets() -> dict[str, dict]:
    catalog = json.loads(files(__package__).joinpath("pretrained_assets.json").read_bytes())
    return {asset["id"]: asset for asset in catalog}


def _verify_archive(asset: dict, source: Path) -> str:
    algorithm, expected = asset["publisher_fingerprint"].split(":")
    if source.stat().st_size != asset["bytes"]:
        raise TrainingError("Official asset size mismatch.")
    sha256 = raw_file_sha256(source)
    if algorithm == "md5":
        with source.open("rb") as stream:
            valid = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest() == expected
    elif algorithm == "sha256-prefix":
        valid = sha256.startswith(expected)
    else:
        valid = algorithm == "sha256" and sha256 == expected
    if not valid:
        raise TrainingError("Official asset fingerprint mismatch.")
    return sha256


def _payload(asset: dict, root: Path) -> Path:
    return root / (asset.get("member") or asset["filename"])


def _receipt(asset: dict, root: Path) -> dict:
    source = root / asset["filename"]
    sha256 = _verify_archive(asset, source)
    payload = _payload(asset, root)
    member = asset.get("member")
    if member:
        local = Workspace(root).path(member)
        is_directory = asset["format"] == "imagefolder"
        if not (local.is_dir() if is_directory else local.is_file()):
            raise TrainingError("The extracted asset payload is missing.")
        local_digest = fingerprint_path(local) if is_directory else raw_file_sha256(local)
    else:
        local_digest = sha256
    return {
        # Research decisions can be updated independently of an immutable receipt.
        "asset": {key: value for key, value in asset.items() if key != "research_review"},
        "archive_sha256": sha256, "local_sha256": local_digest,
        "local_path": payload.relative_to(root).as_posix(),
        "local_bytes": payload.stat().st_size if payload.is_file() else None,
        "verification": "publisher fingerprint and locally computed SHA-256",
    }


def verify(workspace: Workspace, asset: dict) -> tuple[Path, dict]:
    root = workspace.path(f"{ASSET_ROOT}/{asset['id']}")
    if not root.is_dir():
        raise TrainingError("The official asset has not been staged in this Workspace.")
    asset_workspace = Workspace(root)
    asset_workspace.path(asset["filename"])
    recorded = json.loads(asset_workspace.path("asset.json").read_bytes())
    actual = _receipt(asset, root)
    if actual != recorded:
        raise TrainingError("Staged asset receipt or local payload fingerprint mismatch.")
    return _payload(asset, root), actual


def _extract(asset: dict, source: Path, root: Path) -> None:
    member = asset.get("member")
    if not member:
        return
    if asset["format"] != "imagefolder":
        target = Workspace(root).path(member, writable=True)
        target.parent.mkdir()
        with zipfile.ZipFile(source) as archive, archive.open(member) as stream, target.open("xb") as output:
            shutil.copyfileobj(stream, output)
        return

    train = PurePosixPath(member)
    output_workspace = Workspace(root)
    with tarfile.open(source, "r:gz") as archive:
        for entry in archive:
            relative = PurePosixPath(entry.name)
            if not relative.is_relative_to(train) or entry.isdir():
                continue
            target = output_workspace.path(relative.as_posix(), writable=True)
            if not entry.isfile() or len(relative.parts) != len(train.parts) + 2:
                raise TrainingError("Unexpected member in the official auxiliary Train archive.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as stream, target.open("xb") as output:
                shutil.copyfileobj(stream, output)


def fetch(workspace: Workspace, asset: dict) -> tuple[Path, dict]:
    root = workspace.path(f"{ASSET_ROOT}/{asset['id']}", writable=True)
    if root.exists():
        return verify(workspace, asset)
    root.parent.mkdir(parents=True, exist_ok=True)
    guard_training_write(root.parent, asset["bytes"] * (3 if "member" in asset else 1))
    with TemporaryDirectory(prefix=".fetch-", dir=root.parent) as temporary:
        stage = Path(temporary) / "asset"
        stage.mkdir()
        source = stage / asset["filename"]
        with urlopen(asset["url"], timeout=60) as response, source.open("xb") as stream:
            if not response.geturl().startswith("https://"):
                raise TrainingError("Official asset redirects must remain on HTTPS.")
            remaining = asset["bytes"]
            while chunk := response.read(min(1024 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise TrainingError("Download exceeded the published asset size.")
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        _verify_archive(asset, source)
        _extract(asset, source, stage)
        receipt = _receipt(asset, stage)
        atomic_write_json(stage / "asset.json", receipt)
        try:
            stage.rename(root)
        except OSError:
            if root.exists():
                return verify(workspace, asset)
            raise
    return _payload(asset, root), receipt
