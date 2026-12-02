"""Pin, package, fetch and atomically install portable bundles."""

import hashlib
import http.client
import os
import re
import stat
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory
from time import sleep
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import Field, model_validator

from ..data.preprocessing.console import fresh_output, protect_source_data
from ..pipeline.store import RunStore
from ..workspace import Workspace, is_link
from .bundle import MAX_MANIFEST_BYTES
from .contracts import Contract, SchemaVersion
from .portable import (
    MANIFEST, MAX_ARCHIVE_BYTES, MAX_FILES, PORTABLE_ROOT, SUMS, FileRecord, PortableError, RuntimeProfile,
    file_record, read_manifest, read_small, verify_portable,
)
from .visual_config import SHA256

DEFAULT_DISTRIBUTION = Path(__file__).with_name("default-bundle.json")
CHUNK = 1024**2
RETRIES = 3
ZIP_MAGIC = b"PK\x03\x04"
Progress = Callable[[int, int], None]


class ProviderUnavailable(PortableError):
    """The provider could not supply an archive. Another provider may be tried."""


def _drive_file(value: str) -> tuple[str, str | None]:
    if re.fullmatch(r"[A-Za-z0-9_-]{10,200}", value):
        return value, None
    url = urlsplit(value)
    if url.scheme == "https" and url.netloc == "drive.google.com":
        match = re.fullmatch(r"/file/d/([\w-]+)(?:/(?:view|edit|preview))?/?", url.path, re.ASCII)
        query = parse_qs(url.query)
        ids = query.get("id", []) if url.path in ("/open", "/uc") else []
        keys = query.get("resourcekey", [])
        candidate = match[1] if match else ids[0] if len(ids) == 1 else ""
        if (re.fullmatch(r"[A-Za-z0-9_-]{10,200}", candidate)
                and (not keys or len(keys) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{1,200}", keys[0]))):
            return candidate, keys[0] if keys else None
    raise ValueError("Use a Google Drive file ID or a supported drive.google.com file URL.")


def _github_api(url: str) -> bool:
    return bool(re.fullmatch(r"https://api\.github\.com/repos/[\w.-]+/[\w.-]+/releases/assets/[0-9]+", url, re.ASCII))


class Distribution(Contract):
    schema_version: SchemaVersion = 1
    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
    release_version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    application_version: str
    expected_bundle_id: SHA256
    archive: FileRecord
    runtime_profiles: tuple[RuntimeProfile, ...] = Field(min_length=1, max_length=8)
    github_release_url: str | None = None
    google_drive_file: str | None = None
    research_only: Literal[True] = True
    deployment_eligible: Literal[False] = False
    redistribution_verified: Literal[False] = False

    @property
    def filename(self) -> str:
        return f"{self.name}-v{self.release_version}.zip"

    @model_validator(mode="after")
    def check_providers(self):
        url = self.github_release_url
        if url and not (_github_api(url) or re.fullmatch(
                r"https://github\.com/[\w.-]+/[\w.-]+/releases/download/(?!latest/)[A-Za-z0-9._%+-]+/[A-Za-z0-9._%+-]+",
                url, re.ASCII)):
            raise ValueError("Use a version-specific GitHub release asset URL or its asset API endpoint.")
        if self.google_drive_file is not None:
            _drive_file(self.google_drive_file)
        return self


def read_distribution(path: Path = DEFAULT_DISTRIBUTION) -> Distribution:
    try:
        result = Distribution.model_validate_json(read_small(path))
        if result.application_version != version("ict-pipeline"):
            raise PortableError("distribution_application_incompatible")
        return result
    except FileNotFoundError:
        raise PortableError("distribution_manifest_missing") from None
    except (OSError, ValueError):
        raise PortableError("invalid_distribution_manifest") from None


def _target(workspace: Workspace, dist: Distribution) -> Path:
    return workspace.path(f"{PORTABLE_ROOT}/{dist.expected_bundle_id}", writable=True)


def _verified_install(target: Path, dist: Distribution):
    manifest = verify_portable(target, dist.expected_bundle_id)
    if manifest.runtime_profiles != dist.runtime_profiles:
        raise PortableError("distribution_runtime_mismatch")
    return manifest


def resolve_default(workspace: Workspace, distribution: Distribution | None = None) -> tuple[str, str]:
    dist = distribution or read_distribution()
    target = _target(workspace, dist)
    if not target.exists():
        raise PortableError("default_bundle_missing")
    _verified_install(target, dist)
    return f"{PORTABLE_ROOT}/{dist.expected_bundle_id}/{MANIFEST}", dist.expected_bundle_id


def create_archive(root: Path, expected_id: str, destination: Path) -> dict:
    manifest = verify_portable(root, expected_id)
    protect_source_data(destination, Path.cwd())
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(root.resolve()):
        raise PortableError("portable_archive_destination_exists_or_invalid")
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = sorted({MANIFEST, SUMS, *manifest.files})
    sizes = {name: (root / name).stat().st_size for name in names}
    size = sum(sizes.values())
    if disk_usage(destination.parent).free < size + MAX_MANIFEST_BYTES:
        raise PortableError("portable_insufficient_storage")
    with TemporaryDirectory(prefix=".ict-archive-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "archive.zip"
        with zipfile.ZipFile(stage, "x", compression=zipfile.ZIP_STORED) as archive:
            for name in names:
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                info.file_size = sizes[name]
                with (root / name).open("rb") as source, archive.open(info, "w") as output:
                    copyfileobj(source, output, CHUNK)
        record = file_record(stage)
        with stage.open("rb") as stream, zipfile.ZipFile(stream) as archive:
            _inventory(archive, expected_id)
            for name in names:
                with archive.open(name) as source:
                    sha = hashlib.file_digest(source, "sha256").hexdigest()
                expected = manifest.files.get(name)
                if sha != (expected.sha256 if expected else file_record(root / name).sha256):
                    raise PortableError("portable_archive_integrity_failure")
        # Publish the closed, checked file without ever replacing an existing destination.
        os.link(stage, destination)
    return {"files": sizes, "uncompressed_bytes": size, "archive": record.model_dump(mode="json"),
            "portable_id": manifest.portable_id, "github_release_size_eligible": record.bytes < 2 * 1024**3}


@contextmanager
def _verified_zip(path: Path, pin: FileRecord):
    try:
        info = path.lstat()
        if is_link(info) or not stat.S_ISREG(info.st_mode):
            raise PortableError("unsafe_portable_archive")
        with path.open("rb") as stream:
            if (os.fstat(stream.fileno()).st_size != pin.bytes or stream.read(4) != ZIP_MAGIC):
                raise PortableError("portable_archive_size_or_format_mismatch")
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin.sha256:
                raise PortableError("portable_archive_hash_mismatch")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                yield archive
    except (OSError, zipfile.BadZipFile, RuntimeError, EOFError):
        raise PortableError("unreadable_portable_archive") from None


def _inventory(archive: zipfile.ZipFile, pin: str):
    entries = archive.infolist()
    if not 1 <= len(entries) <= MAX_FILES or sum(entry.file_size for entry in entries) > MAX_ARCHIVE_BYTES:
        raise PortableError("portable_zip_expansion_limit")
    folded = set()
    try:
        for entry in entries:
            name = entry.filename
            Workspace.relative_parts(name)
            if (name != entry.orig_filename or len(name) > 256 or name.casefold() in folded
                    or entry.flag_bits & 1 or entry.external_attr & 0x410
                    or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or entry.file_size <= 0
                    or entry.file_size > 200 * max(1, entry.compress_size)):
                raise ValueError
            folded.add(name.casefold())
    except ValueError:
        raise PortableError("unsafe_portable_zip_entry") from None
    entries = {entry.filename: entry for entry in entries}
    if MANIFEST not in entries or SUMS not in entries or max(
            entries[MANIFEST].file_size, entries[SUMS].file_size) > MAX_MANIFEST_BYTES:
        raise PortableError("portable_zip_manifest_missing_or_oversize")
    with archive.open(MANIFEST) as stream:
        manifest = read_manifest(stream.read(MAX_MANIFEST_BYTES + 1), pin)
    if (set(entries) != {MANIFEST, SUMS, *manifest.files}
            or any(entries[name].file_size != record.bytes for name, record in manifest.files.items())):
        raise PortableError("portable_zip_inventory_mismatch")
    return manifest, entries


def install_archive(workspace: Workspace, dist: Distribution, path: Path):
    target = _target(workspace, dist)
    lock = workspace.path(f"{PORTABLE_ROOT}/.locks", writable=True)
    with RunStore(lock, target.name).lock(wait_seconds=30):
        with _verified_zip(path, dist.archive) as archive:
            manifest, entries = _inventory(archive, dist.expected_bundle_id)
            if manifest.runtime_profiles != dist.runtime_profiles:
                raise PortableError("distribution_runtime_mismatch")
            if target.exists():
                return target, _verified_install(target, dist)
            size = sum(entry.file_size for entry in entries.values())
            if disk_usage(target.parent).free < size + MAX_MANIFEST_BYTES:
                raise PortableError("portable_insufficient_storage")
            with fresh_output(target, path) as stage:
                for name, entry in entries.items():
                    output = stage / name
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as source, output.open("xb") as dest:
                        remaining = entry.file_size
                        while chunk := source.read(min(CHUNK, remaining + 1)):
                            remaining -= len(chunk)
                            if remaining < 0:
                                raise PortableError("portable_zip_expansion_limit")
                            dest.write(chunk)
                        if remaining:
                            raise PortableError("portable_zip_size_mismatch")
                _verified_install(stage, dist)
        return target, _verified_install(target, dist)


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        domain = url.hostname or ""
        if (url.scheme != "https" or url.username or url.password or not (
                domain in ("github.com", "api.github.com", "drive.google.com", "drive.usercontent.google.com",
                           "www.googleapis.com", "content.googleapis.com", "storage.googleapis.com")
                or domain.endswith((".githubusercontent.com", ".googleusercontent.com")))):
            raise PortableError("provider_redirect_rejected")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _provider(dist: Distribution, provider: str) -> tuple[str, dict[str, str]]:
    if provider == "github" and dist.github_release_url:
        url = dist.github_release_url
        token = os.environ.get("ICT_GITHUB_TOKEN") if _github_api(url) else None
        return url, {"Authorization": f"Bearer {token}"} if token else {}
    if provider == "drive" and dist.google_drive_file:
        file_id, resource_key = _drive_file(dist.google_drive_file)
        token = os.environ.get("ICT_DRIVE_TOKEN")
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        else:
            key = os.environ.get("ICT_DRIVE_API_KEY")
            if not key:
                query = {"id": file_id, "export": "download", "confirm": "t"}
                if resource_key:
                    query["resourcekey"] = resource_key
                return f"https://drive.usercontent.google.com/download?{urlencode(query)}", {}
            headers["X-Goog-Api-Key"] = key
        if resource_key:
            headers["X-Goog-Drive-Resource-Keys"] = f"{file_id}/{resource_key}"
        query = urlencode({"alt": "media", "supportsAllDrives": "true"})
        return f"https://www.googleapis.com/drive/v3/files/{file_id}?{query}", headers
    raise ProviderUnavailable("download_provider_not_configured")


def _receive(opener, url: str, private_headers: dict[str, str], part: Path, pin: FileRecord, progress: Progress):
    offset = part.stat().st_size if part.exists() else 0
    request = Request(url, headers={"Accept": "application/octet-stream", "Accept-Encoding": "identity"})
    for name, value in private_headers.items():
        request.add_unredirected_header(name, value)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with opener.open(request, timeout=30) as response:
        if (response.headers.get("Content-Type")
                and response.headers.get_content_type() in ("text/html", "application/json", "text/plain")):
            raise ProviderUnavailable("provider_returned_non_archive")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise PortableError("provider_returned_encoded_response")
        if response.status == 200:
            offset = 0
        elif (response.status != 206 or not offset
              or response.headers.get("Content-Range") != f"bytes {offset}-{pin.bytes - 1}/{pin.bytes}"):
            raise PortableError("provider_invalid_range")
        length = response.headers.get("Content-Length")
        if length is not None and length != str(pin.bytes - offset):
            raise PortableError("provider_archive_size_mismatch")
        if not offset:
            first = response.read(4)
            if first != ZIP_MAGIC:
                raise PortableError("provider_archive_format_mismatch")
        with part.open("ab" if offset else "wb") as output:
            if not offset:
                output.write(first)
                offset = len(first)
            while chunk := response.read(CHUNK):
                offset += len(chunk)
                if offset > pin.bytes:
                    raise PortableError("provider_archive_size_mismatch")
                output.write(chunk)
                progress(offset, pin.bytes)
        if offset != pin.bytes:
            raise EOFError
        progress(offset, pin.bytes)


def download_install(workspace: Workspace, dist: Distribution, provider: str, progress: Progress):
    target = _target(workspace, dist)
    if target.exists():
        return target, _verified_install(target, dist)
    cache = workspace.path(f"{PORTABLE_ROOT}/.archives", writable=True)
    lock = workspace.path(f"{PORTABLE_ROOT}/.download-locks", writable=True)
    sha = dist.archive.sha256
    with RunStore(lock, sha).lock(wait_seconds=30):
        final = Workspace(cache).path(f"{sha}.zip")
        if target.exists():
            return target, _verified_install(target, dist)
        if final.exists():
            return install_archive(workspace, dist, final)
        url, private_headers = _provider(dist, provider)
        part = Workspace(cache).path(f"{sha}.{provider}.part")
        cache.mkdir(parents=True, exist_ok=True)
        if part.exists():
            info = part.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > dist.archive.bytes:
                raise PortableError("unsafe_cached_partial")
        remaining = dist.archive.bytes - (part.stat().st_size if part.exists() else 0)
        if disk_usage(cache).free < remaining + MAX_MANIFEST_BYTES:
            raise PortableError("portable_insufficient_storage")
        opener = build_opener(_HTTPSRedirect())
        for attempt in range(RETRIES):
            try:
                if not part.exists() or part.stat().st_size < dist.archive.bytes:
                    _receive(opener, url, private_headers, part, dist.archive, progress)
                break
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 416 and part.exists():
                    part.unlink()
                elif status in (401, 403, 404):
                    raise ProviderUnavailable(f"provider_access_denied_or_missing_http_{status}") from None
                elif status not in (408, 429, 500, 502, 503, 504):
                    raise PortableError("provider_http_failure") from None
            except (URLError, OSError, EOFError, http.client.HTTPException):
                pass
            except PortableError:
                part.unlink(missing_ok=True)
                raise
            if attempt == RETRIES - 1:
                raise ProviderUnavailable("provider_download_incomplete_use_local_install") from None
            sleep(1 + attempt)
        try:
            with _verified_zip(part, dist.archive) as archive:
                _inventory(archive, dist.expected_bundle_id)
        except PortableError:
            part.unlink(missing_ok=True)
            raise
        os.link(part, final)
        part.unlink()
        return install_archive(workspace, dist, final)


def prepare_default(
    workspace: Workspace, dist: Distribution, *,
    local: Path | None, provider: Literal["github", "drive"] | None,
    nearby: Path, progress: Progress, status: Callable[[str], None],
):
    if local is not None:
        status("Verifying selected local archive.")
        return install_archive(workspace, dist, local)
    if _target(workspace, dist).exists():
        status("Verifying existing installed bundle.")
        target = _target(workspace, dist)
        return target, _verified_install(target, dist)
    if provider is None and nearby.exists():
        status("Verifying local archive.")
        return install_archive(workspace, dist, nearby)
    for candidate in (provider,) if provider else ("github", "drive"):
        status(f"Preparing model from {candidate} (verified cache or download).")
        try:
            return download_install(workspace, dist, candidate, progress)
        except ProviderUnavailable as exc:
            status(f"{candidate}: {exc.code}")
    raise ProviderUnavailable("all_selected_model_providers_unavailable")
