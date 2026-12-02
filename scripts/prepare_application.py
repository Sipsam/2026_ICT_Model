"""Windows package/checkout installer and single-server launcher."""

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".ict-install.json"
LOCK = ROOT / "configs" / "application" / "windows-cpu.txt"
PROFILE = "windows-amd64-python311-cpu"
HOST = "127.0.0.1"


def status(message):
    print(message, flush=True)


def command(*args, env=None):
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def ict_args(*args):
    return (sys.executable, "-c", "from ict_pipeline.cli import app; app()", *args)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def install_python():
    status("Validating Windows CPU runtime and Python dependencies.")
    if (platform.system(), platform.machine(), platform.python_version()) != ("Windows", "AMD64", "3.11.9"):
        raise ValueError("Use Python 3.11.9 x64 on Windows.")
    pins = dict(line.split("==", 1) for line in LOCK.read_text().splitlines() if line and not line.startswith("#"))
    cpu = {name: pins.pop(name) for name in ("torch", "torchvision")}
    pip = (sys.executable, "-m", "pip")
    if any(package_version(name) != v for name, v in cpu.items()):
        command(*pip, "install", "--index-url", "https://download.pytorch.org/whl/cpu",
                "--no-deps", *(f"{name}=={v}" for name, v in cpu.items()))
    if any(package_version(name) != v for name, v in pins.items()):
        command(*pip, "install", "--no-deps", *(f"{name}=={v}" for name, v in pins.items()))
    install_project(pip)
    command(*pip, "check")


def install_project(pip):
    import hashlib

    wheels = sorted((ROOT / "packages").glob("ict_pipeline-*.whl"))
    if len(wheels) > 1:
        raise ValueError("The delivery must contain exactly one application wheel.")
    if wheels:
        source = wheels[0]
        with source.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        source = ROOT
        files = [ROOT / "pyproject.toml", ROOT / "README.md", *sorted(
            p for p in (ROOT / "src" / "ict_pipeline").rglob("*") if p.is_file() and "__pycache__" not in p.parts
        )]
        fingerprint = hashlib.sha256(b"".join(
            path.relative_to(ROOT).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
            for path in files
        )).hexdigest()
    receipt = Path(sys.prefix) / "ict-application-source.txt"
    if (receipt.is_file() and receipt.read_text().strip() == fingerprint and package_version("ict-pipeline")):
        return
    command(*pip, "install", "--force-reinstall", "--no-deps", "--no-build-isolation", str(source))
    receipt.write_text(fingerprint + "\n")


def frontend_source_id(root):
    from ict_pipeline.workspace import digest_json, fingerprint_path

    inputs = ("src", "public", "index.html", "package.json", "package-lock.json", ".npmrc")
    files = sorted({*(root / name for name in inputs), *root.glob("tsconfig*.json"), *root.glob("vite.config.*")})
    return digest_json({p.name: fingerprint_path(p) for p in files if p.exists()})


def frontend(args, app_root, workspace):
    from fastapi import FastAPI

    from ict_pipeline.app.frontend import FrontendBuildError, install_frontend
    from ict_pipeline.workspace import atomic_write_json, fingerprint_path

    status("Checking production frontend.")
    root = ROOT / "frontend"
    dest = Path(args.frontend_dist).absolute() if args.frontend_dist else root / "dist"

    def validate():
        install_frontend(FastAPI(), dest, app_root=app_root, model_root=workspace)

    if args.frontend_dist:
        validate()
        return dest
    has_source = (root / "src").is_dir()
    source_id = frontend_source_id(root) if has_source else None
    receipt = root / "ict-build.json"
    try:
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if (not has_source or record["source"] == source_id) and record["dist"] == fingerprint_path(dest):
            validate()
            status("Reusing verified frontend build.")
            return dest
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not has_source:
        raise FrontendBuildError("The packaged frontend is missing or differs from its build receipt.")
    npm = shutil.which("npm.cmd")
    node = shutil.which("node.exe")
    for executable, minimum, major in ((node, (24, 22, 1), 24), (npm, (11, 19, 1), 11)):
        if executable is None:
            raise ValueError("Building the frontend requires Node.js 24.22.1+ (24.x) and npm 11.19.1+ (11.x).")
        value = subprocess.check_output((executable, "--version"), text=True).strip().removeprefix("v")
        parsed = tuple(map(int, value.split(".")))
        if parsed < minimum or parsed[0] != major:
            raise ValueError("Building the frontend requires Node.js 24.22.1+ (24.x) and npm 11.19.1+ (11.x).")
    command(npm, "--prefix", str(root), "ci")
    command(npm, "--prefix", str(root), "run", "build")
    validate()
    atomic_write_json(receipt, {"source": source_id, "dist": fingerprint_path(dest)})
    return dest


def setup(args, config):
    from sqlalchemy import select

    from ict_pipeline.app.db.models import user
    from ict_pipeline.app.db.session import Database
    from ict_pipeline.app.settings import AppSettings
    from ict_pipeline.inspection.distribution import (
        ProviderUnavailable,
        prepare_default,
        read_distribution,
    )
    from ict_pipeline.inspection.portable_predictors import runtime_profile
    from ict_pipeline.workspace import Workspace, atomic_write_json

    dist = read_distribution()
    status("Checking exact CPU runtime profile and native operators.")
    if runtime_profile("cpu") not in dist.runtime_profiles:
        raise ValueError("The installed CPU runtime does not match the pinned Portable Bundle profile.")
    base = Path(os.environ["LOCALAPPDATA"]) / "ICT" / "PoC"
    model = Workspace(Path(args.model_workspace or os.environ.get("ICT_WORKSPACE") or
                           config.get("model_workspace") or base / "models"))
    settings = AppSettings.load(Path(args.app_root or config.get("app_root") or base / "application").absolute())
    if settings.root.is_relative_to(model.root) or model.root.is_relative_to(settings.root):
        raise ValueError("Use separate application and model roots.")

    last = 0.0

    def progress(done, total):
        nonlocal last
        now = time.monotonic()
        if done == total or now - last >= 2:
            status(f"Download {done:,}/{total:,} bytes")
            last = now

    try:
        bundle, manifest = prepare_default(
            model, dist, local=Path(args.local_archive).absolute() if args.local_archive else None,
            provider=args.provider, nearby=ROOT / "dist" / dist.filename, progress=progress, status=status,
        )
    except ProviderUnavailable:
        status(f"Download manually from {dist.github_release_url} or {dist.google_drive_file}.")
        status("Run setup.bat -LocalArchive <path-to-zip> to verify and install it.")
        raise
    status(f"Verified Portable Bundle {manifest.portable_id}")
    dest = frontend(args, settings.root, model.root)
    status("Initializing or upgrading the inspection database.")
    command(*ict_args("app", "db", "upgrade", "--app-root", str(settings.root)))
    command(*ict_args("app", "config", "--app-root", str(settings.root)))
    port = args.port or config.get("port", 8000)
    atomic_write_json(CONFIG, {
        "profile": PROFILE, "version": dist.application_version, "model_workspace": str(model.root),
        "bundle": (bundle / "portable.json").relative_to(model.root).as_posix(),
        "expected_bundle_id": dist.expected_bundle_id, "app_root": str(settings.root),
        "frontend_dist": str(dest), "device": "cpu", "host": HOST, "port": port,
        "custom_frontend": bool(args.frontend_dist),
    })
    db = Database(settings)
    try:
        with db.transaction() as connection:
            has_admin = connection.scalar(select(user.c.id).where(user.c.role == "admin").limit(1))
    finally:
        db.engine.dispose()
    if not has_admin:
        app_root = str(settings.root).replace("'", "''")
        status("Before the first start, create the administrator in PowerShell from this folder:")
        status(
            ".\\.ict-venv\\Scripts\\ict.exe app auth bootstrap-admin "
            f"--app-root '{app_root}' --username ict-admin --display-name 'ICT Administrator'"
        )
    status(f"Setup complete. Then run start.bat and open http://{HOST}:{port}/ after readiness.")


def readiness(process, url, no_browser, stopped):
    opener = build_opener(ProxyHandler({}))
    while process.poll() is None and not stopped.is_set():
        try:
            with opener.open(url + "ready", timeout=2) as response:
                payload = json.load(response)
            if payload["status"] == "ready":
                status(f"HTTP ready. Open {url}")
                if not no_browser:
                    webbrowser.open(url)
            else:
                status("Startup failed: unexpected model readiness response.")
            return
        except HTTPError as exc:
            exc.close()
            status(f"Startup failed: readiness returned HTTP {exc.code}. See server output.")
            return
        except (URLError, TimeoutError):
            stopped.wait(1)


def start(args, config):
    from fastapi import FastAPI

    from ict_pipeline.app.db.session import Database
    from ict_pipeline.app.frontend import install_frontend
    from ict_pipeline.app.settings import AppSettings
    from ict_pipeline.inspection.distribution import read_distribution

    if not config:
        raise ValueError("Run setup.bat first.")
    dist = read_distribution()
    if (config["profile"], config["version"], config["expected_bundle_id"], config["device"], config["host"]) != (
        PROFILE, dist.application_version, dist.expected_bundle_id, "cpu", HOST
    ):
        raise ValueError("Installed configuration does not match the current application. Run setup.bat.")
    port = args.port or config["port"]
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Use a TCP port from 1 to 65535.")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            raise ValueError(f"Port {port} is in use. Stop the existing server or use start.bat -Port <port>.") from None
    env = {**os.environ, "ICT_DEVICE": config["device"], "ICT_PRECISION": "fp32"}
    status("Checking database readiness.")
    settings = AppSettings.load(Path(config["app_root"]))
    settings.verify_storage_paths()
    if not settings.database.is_file():
        raise ValueError("Inspection database missing. Run setup.bat.")
    db = Database(settings)
    try:
        status(f"Database ready at revision {db.ready()}.")
    finally:
        db.engine.dispose()
    status("Checking frontend readiness.")
    install_frontend(FastAPI(), Path(config["frontend_dist"]), app_root=Path(config["app_root"]),
                     model_root=Path(config["model_workspace"]))
    status("Frontend ready. Verifying and initializing the model. This may take several minutes.")
    with subprocess.Popen(ict_args(
        "--workspace", config["model_workspace"], "serve", "--bundle", config["bundle"],
        "--expected-bundle-id", config["expected_bundle_id"], "--app-root", config["app_root"],
        "--frontend-dist", config["frontend_dist"], "--host", HOST, "--port", str(port),
    ), cwd=ROOT, env=env) as process:
        stopped = threading.Event()
        threading.Thread(target=readiness, daemon=True, args=(
            process, f"http://{HOST}:{port}/", args.no_browser, stopped,
        )).start()
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Ctrl+C is delivered to the child in the same Windows console.
            return process.wait()
        finally:
            stopped.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model-workspace")
    parser.add_argument("--app-root")
    parser.add_argument("--frontend-dist")
    parser.add_argument("--port", type=int)
    acquisition = parser.add_mutually_exclusive_group()
    acquisition.add_argument("--provider", choices=("github", "drive"))
    acquisition.add_argument("--local-archive")
    args = parser.parse_args()
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
        if args.start:
            return start(args, config)
        if not args.frontend_dist and config.get("custom_frontend"):
            args.frontend_dist = config["frontend_dist"]
        install_python()
        setup(args, config)
    except Exception as exc:
        status(f"Application {'startup' if args.start else 'setup'} failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
