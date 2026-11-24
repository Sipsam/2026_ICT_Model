"""Pinned, image-only AI Hub archive acquisition and source preservation."""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from time import sleep
from typing import Literal
from urllib.request import Request, urlopen
from uuid import uuid4

from pydantic import Field

from ..pipeline.store import RunStore
from ..workspace import Workspace, atomic_write_json, fingerprint_path
from .archives import Archive, IncompleteArchive, _BundleZIP, _bundle_parts, _parts, _portable_key
from .image_contracts import Contract, Hash, Identifier
from .ingestion import check_destination
from .model import DataError, Progress, Split
from .naming import translated
from .preprocessing.common import raw_file_sha256
from .preprocessing.console import fresh_output
from .providers import DownloadProvider, RetryableDownload

LIST_URL = "https://www.aihub.or.kr/aihubdata/data/aJaxS3FileList.do?dataSetSn=71900&dataPckageSn="
SPLITS = {"train": ("Training", "training-main"), "validation": ("Validation", "validation-main")}


class ArchiveSpec(Contract):
    key: int = Field(gt=0)
    provider_path: str
    size: int = Field(gt=0)
    archive_sha256: Hash

    @property
    def name(self) -> str:
        return self.provider_path.rsplit("/", 1)[-1]

    @property
    def extensions(self) -> tuple[str, ...]:
        return (".json",) if "_annotations_" in (translated(Path(self.name).stem, all_soldering_types=True) or "") else (
            ".jpg", ".jpeg", ".png",
        )


class ImageSelection(Contract):
    dataset_key: Literal[71900]
    release: Identifier
    archives: dict[Literal["train", "validation"], tuple[ArchiveSpec, ...]]

    def select(self, split: str) -> tuple[ArchiveSpec, ...]:
        if split not in SPLITS or not (specs := self.archives.get(split)):
            raise DataError("Choose a supplier split present in the image selection.")
        if len({item.key for item in specs}) != len(specs) or len({_portable_key(item.name) for item in specs}) != len(specs):
            raise DataError("Selection contains duplicate file keys or archive names.")
        paired: dict[str, set[str]] = {"images": set(), "annotations": set()}
        for item in specs:
            parts = _parts(item.provider_path)
            folder = translated(Path(item.name).stem, all_soldering_types=True) or ""
            if (not item.name.endswith(".zip") or len(parts) < 3 or parts[-3] != SPLITS[split][0]
                    or not folder.startswith((f"{split}_images_", f"{split}_annotations_"))):
                raise DataError("Selection must contain only main-soldering image or JSON archives for that split.")
            _, kind, category = folder.split("_", 2)
            paired[kind].add(category)
        if paired["images"] != paired["annotations"] or not paired["images"]:
            raise DataError("Select corresponding image and JSON folders within the supplier split.")
        return specs


def verify_catalog(specs: tuple[ArchiveSpec, ...]) -> None:
    request = Request(LIST_URL, headers={"X-Requested-With": "XMLHttpRequest"})
    with urlopen(request, timeout=30) as response:
        rows = json.loads(response.read(8 * 1024 * 1024))["list"]
    by_key = {row["fileSn"]: (row["fileStreCours"], row["fileSize"]) for row in rows}
    if any(by_key.get(item.key) != (item.provider_path, item.size) for item in specs):
        raise DataError("Provider file list differs from the pinned release selection.")


def _zip_stream(archive: Archive, stream):
    return io.BufferedReader(_BundleZIP(stream, archive.parts))


def _verified_archives(tar: Path, specs: tuple[ArchiveSpec, ...], split: str) -> list[tuple[ArchiveSpec, Archive]]:
    archives = _bundle_parts(tar, split)
    by_name = {archive.name: archive for archive in archives}
    if len(by_name) != len(archives) or by_name.keys() != {spec.name for spec in specs}:
        raise IncompleteArchive("TAR membership differs from the pinned selection.")
    with tar.open("rb") as stream:
        for spec in specs:
            archive = by_name[spec.name]
            if sum(part.size for part in archive.parts) != spec.size:
                raise IncompleteArchive("ZIP size differs from the pinned selection.")
            with _zip_stream(archive, stream) as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != spec.archive_sha256:
                    raise IncompleteArchive("ZIP SHA-256 differs from the pinned selection.")
    return [(spec, by_name[spec.name]) for spec in specs]


def _verify_zip(spec: ArchiveSpec, archive: Archive, *, original: Workspace | None = None) -> None:
    with archive.open() as z:
        members = archive.members(z, spec.extensions, image_only=True)
        if original is not None:
            folder = Path(spec.name).stem
            target = original.path(folder)
            if {p.name for p in target.iterdir()} != members.keys():
                raise DataError("Existing extracted entries differ from their ZIP.")
        for name, entry in members.items():
            if original is None:
                with z.open(entry) as stream:
                    while stream.read(1024 * 1024):
                        pass
            else:
                # Older receipts lack a tree fingerprint. Rebuild the expected
                # digest from the pinned ZIP while its member CRC is verified.
                with z.open(entry) as source:
                    expected = hashlib.file_digest(source, "sha256").hexdigest()
                if raw_file_sha256(original.path(f"{folder}/{name}")) != expected:
                    raise DataError("Existing extracted file differs from its pinned ZIP member.")


@dataclass(frozen=True)
class ImageAcquisition:
    workspace: Workspace
    selection: ImageSelection
    split: str

    @property
    def release(self) -> str:
        return f"data/raw/aihub-71900/{self.selection.release}"

    @property
    def name(self) -> str:
        return SPLITS[self.split][1]

    def download(self, provider: DownloadProvider, approved: bool, progress: Progress) -> dict:
        specs = self.selection.select(self.split)
        total = sum(s.size for s in specs)
        tar = self.workspace.path(f"{self.release}/{self.name}.tar")
        if tar.exists():
            _verified_archives(tar, specs, self.split)
            return {"reused": True, "bytes": total, "archives": len(specs)}
        if not approved:
            return {"preview": True, "bytes": total, "file_keys": [s.key for s in specs], "split": self.split}
        locks = self.workspace.path("data/interim/.ict-acquisition", writable=True)
        with RunStore(locks, f"{self.selection.release}-{self.split}".lower().replace(".", "-")).lock():
            if tar.exists():
                _verified_archives(tar, specs, self.split)
                return {"reused": True, "bytes": total, "archives": len(specs)}
            verify_catalog(specs)
            cap = total + 64 * 1024 * 1024
            check_destination(tar.parent, cap)
            tar.parent.mkdir(parents=True, exist_ok=True)
            provider.preflight()
            for attempt in range(3):
                partial = tar.with_name(f"{self.name}-{uuid4().hex}.tar.partial")
                check_destination(tar.parent, cap)
                try:
                    provider.download(71900, Split(self.split, tuple(s.key for s in specs), cap), partial, progress)
                    for spec, archive in _verified_archives(partial, specs, self.split):
                        _verify_zip(spec, archive)
                except (RetryableDownload, IncompleteArchive):
                    if attempt == 2:
                        raise DataError("Image archive transfer failed validation; partial files were preserved.") from None
                    sleep(2 ** attempt)
                else:
                    partial.rename(tar)
                    return {"reused": False, "bytes": total, "archives": len(specs)}
        raise AssertionError("Archive acquisition exited without a result.")

    def extract(self, progress: Progress) -> dict:
        specs = self.selection.select(self.split)
        tar = self.workspace.path(f"{self.release}/{self.name}.tar")
        out = self.workspace.path(f"{self.release}/{self.name}")
        archives = _verified_archives(tar, specs, self.split)
        tar_sha = raw_file_sha256(tar)
        if out.exists():
            root = Workspace(out)
            receipt = json.loads(root.path("provenance.json").read_bytes())
            if receipt.get("bundle_sha256") != tar_sha:
                raise DataError("Existing extraction receipt differs from its TAR.")
            orig = Workspace(root.path("original"))
            if {p.name for p in orig.root.iterdir()} != {Path(s.name).stem for s in specs}:
                raise DataError("Existing original folders differ from the pinned ZIP selection.")
            for i, (spec, archive) in enumerate(archives, 1):
                if raw_file_sha256(root.path(f"zip/{spec.name}")) != spec.archive_sha256:
                    raise DataError("Existing preserved ZIP differs from the pinned SHA-256.")
                if "original_fingerprint" not in receipt:
                    _verify_zip(spec, archive, original=orig)
                progress(i, len(archives))
            if "original_fingerprint" in receipt and fingerprint_path(orig.root) != receipt["original_fingerprint"]:
                raise DataError("Existing original tree differs from its extraction fingerprint.")
            return {"reused": True, "archives": len(specs), "bundle_sha256": tar_sha}
        with fresh_output(out, tar, raw_acquisition=True) as staged:
            (staged / "original").mkdir()
            (staged / "zip").mkdir()
            unpacked = 0
            for spec, archive in archives:
                with archive.open() as z:
                    unpacked += sum(m.file_size for m in archive.members(z, spec.extensions, image_only=True).values())
            check_destination(staged, unpacked + sum(s.size for s in specs))
            for i, (spec, archive) in enumerate(archives, 1):
                folder = staged / "original" / Path(spec.name).stem
                folder.mkdir()
                with tar.open("rb") as stream, _zip_stream(archive, stream) as source, (staged / "zip" / spec.name).open("xb") as target:
                    copyfileobj(source, target)
                if raw_file_sha256(staged / "zip" / spec.name) != spec.archive_sha256:
                    raise DataError("Source ZIP changed during extraction.")
                with archive.open() as z:
                    for name, member in archive.members(z, spec.extensions, image_only=True).items():
                        with z.open(member) as source, (folder / name).open("xb") as target:
                            copyfileobj(source, target)
                progress(i, len(archives))
            if raw_file_sha256(tar) != tar_sha:
                raise DataError("Source TAR changed during extraction.")
            atomic_write_json(staged / "provenance.json", {
                "bundle_sha256": tar_sha, "release": self.selection.release, "list_url": LIST_URL,
                "original_fingerprint": fingerprint_path(staged / "original"),
                "archives": [s.model_dump(mode="json") for s in specs],
            })
        return {"reused": False, "archives": len(specs), "bundle_sha256": tar_sha}
