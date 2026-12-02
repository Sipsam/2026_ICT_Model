"""Validate and serve the local Vite production build."""

import json
import os
import re
import stat
from html.parser import HTMLParser
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from starlette._utils import get_route_path
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from ..workspace import is_link

UI_ROUTES = (
    "/", "/inspection-management", "/data-import", "/results", "/results/{inspection_id}",
    "/login", "/register", "/pending-approval", "/403", "/profile", "/admin/users", "/admin/audit-logs",
    "/defect-types", "/data-management", "/model-management", "/analytics", "/settings",
)
ASSET = re.compile(r"assets/[A-Za-z0-9_-]+-[A-Za-z0-9_-]{8}\.(?:js|css|png|jpe?g|webp|avif|gif|svg|ico|woff2?)")
DETAIL_ID = re.compile(r"[A-Za-z0-9_-]+")


class FrontendBuildError(ValueError):
    """The supplied build cannot be served."""


def _checked_stat(path: Path) -> os.stat_result:
    for parent in reversed(path.parents):
        if is_link(parent.lstat()):
            raise FrontendBuildError("Frontend build paths must not contain links.")
    info = path.lstat()
    if is_link(info):
        raise FrontendBuildError("Frontend build paths must not contain links.")
    return info


def _regular_file(path: Path) -> os.stat_result:
    info = _checked_stat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise FrontendBuildError("Frontend build resources must be regular, unlinked files.")
    return info


def _verify_file(path: Path, label: str, *, read_all: bool = True) -> bytes:
    try:
        if not _regular_file(path).st_size:
            raise FrontendBuildError(f"Empty frontend {label}.")
        with path.open("rb") as source:
            return source.read() if read_all else source.read(1)
    except OSError:
        raise FrontendBuildError(f"Missing or unreadable frontend {label}.") from None


def _strings(chunk: dict, field: str) -> list[str]:
    value = chunk.get(field, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise FrontendBuildError(f"Invalid Vite manifest field: {field}.")
    return value


def _manifest_assets(manifest: object) -> tuple[set[str], str, list[str]]:
    if not isinstance(manifest, dict) or not isinstance(entry := manifest.get("index.html"), dict):
        raise FrontendBuildError("Invalid Vite manifest: missing index.html entry.")
    assets = set()
    for chunk in manifest.values():
        if not isinstance(chunk, dict) or not isinstance(file := chunk.get("file"), str):
            raise FrontendBuildError("Invalid Vite manifest chunk.")
        for field in ("imports", "dynamicImports"):
            if any(key not in manifest for key in _strings(chunk, field)):
                raise FrontendBuildError(f"Unknown Vite manifest chunk in {field}.")
        for path in (file, *_strings(chunk, "css"), *_strings(chunk, "assets")):
            if not ASSET.fullmatch(path):
                raise FrontendBuildError("Unsafe or unhashed frontend asset path in Vite manifest.")
            assets.add(path)
    script, styles = entry["file"], _strings(entry, "css")
    if entry.get("isEntry") is not True or not script.endswith(".js") or not styles:
        raise FrontendBuildError("Invalid Vite manifest: expected an entry script and styles.")
    if any(not style.endswith(".css") for style in styles):
        raise FrontendBuildError("Invalid Vite manifest: expected CSS entry styles.")
    return assets, script, styles


class _EntryDocument(HTMLParser):
    def __init__(self, assets: set[str]):
        super().__init__()
        self.urls = {f"/{path}" for path in assets}
        self.scripts: set[str] = set()
        self.styles: set[str] = set()
        self.has_root = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag not in {"html", "head", "meta", "title", "script", "link", "body", "div"} or any(
            key in {"srcset", "http-equiv", "style"} or key.startswith("on") for key in attributes
        ) or any(
            value not in self.urls for key, value in attrs if key in {"src", "href", "poster"}
        ):
            raise FrontendBuildError("Unexpected resource reference in frontend index.html.")
        if tag == "script":
            if attributes.get("type") != "module" or not attributes.get("src"):
                raise FrontendBuildError("Expected a built module script in frontend index.html.")
            self.scripts.add(attributes["src"])
        if tag == "link" and attributes.get("rel") == "stylesheet" and attributes.get("href"):
            self.styles.add(attributes["href"])
        if tag == "div" and attributes.get("id") == "root":
            self.has_root = True


class _BuildAssets(StaticFiles):
    def __init__(self, directory: Path, assets: set[str]):
        super().__init__(directory=directory, follow_symlink=False)
        self.assets = frozenset(path.removeprefix("assets/") for path in assets)

    def get_path(self, scope: Scope) -> str:
        # Match the allowlist before any normalization of separators or dot segments.
        return get_route_path(scope).removeprefix("/")

    def lookup_path(self, path):
        if path in self.assets:
            file = self.directory / path
            try:
                return str(file), _regular_file(file)
            except (OSError, FrontendBuildError):
                pass
        return "", None

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        # Explicit MIME types keep browser module loading independent of Windows registry settings.
        suffix = Path(full_path).suffix
        media_type = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}.get(suffix)
        if media_type and response.status_code != 304:
            response.headers["Content-Type"] = media_type
        response.headers["X-Content-Type-Options"] = "nosniff"
        scope["state"]["frontend_cache_control"] = "public, max-age=31536000, immutable"
        return response


def install_frontend(app: FastAPI, root: Path, *, app_root: Path, model_root: Path) -> None:
    if not root.is_absolute() or ".." in root.parts:
        raise FrontendBuildError("Use an absolute frontend build root without parent traversal.")
    try:
        if not stat.S_ISDIR(_checked_stat(root).st_mode):
            raise FrontendBuildError("Frontend build root must be a directory.")
        root = root.resolve(strict=True)
    except OSError:
        raise FrontendBuildError("Frontend build root is missing or unreadable. Run the Vite build first.") from None
    for private_root in (app_root, model_root.resolve()):
        if root.is_relative_to(private_root) or private_root.is_relative_to(root):
            raise FrontendBuildError("Keep the frontend build separate from application and model storage.")

    raw_manifest = _verify_file(root / ".vite" / "manifest.json", "Vite manifest")
    index = _verify_file(root / "index.html", "index.html")
    try:
        assets, script, styles = _manifest_assets(json.loads(raw_manifest))
        document = _EntryDocument(assets)
        document.feed(index.decode("utf-8"))
        document.close()
    except (UnicodeError, json.JSONDecodeError):
        raise FrontendBuildError("Invalid frontend index.html or Vite manifest encoding or format.") from None
    if not document.has_root or document.scripts != {f"/{script}"} or document.styles != {
        f"/{style}" for style in styles
    }:
        raise FrontendBuildError("Frontend index.html does not match the Vite entry script and styles.")
    for path in sorted(assets):
        _verify_file(root / path, f"asset {path}", read_all=False)

    async def entry(request: Request):
        inspection_id = request.path_params.get("inspection_id")
        if inspection_id is not None and not DETAIL_ID.fullmatch(inspection_id):
            raise HTTPException(404)
        request.state.frontend_cache_control = "no-cache"
        return HTMLResponse(index if request.method == "GET" else b"", headers={
            "Content-Length": str(len(index)), "X-Content-Type-Options": "nosniff",
        })

    app.mount("/assets", _BuildAssets(root / "assets", assets), name="frontend-assets")
    for route in UI_ROUTES:
        app.add_api_route(route, entry, methods=["GET", "HEAD"], include_in_schema=False)
