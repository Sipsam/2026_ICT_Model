"""Launch the installed v0.2.0 release with a fresh loopback-only AppRoot."""

import argparse
import csv
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from zipfile import ZipFile

PIN = "88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613"
VERSION = "0.2.0"
ROLES = {"admin": "시스템 관리자", "operator": "검사담당자",
         "reviewer": "품질담당자", "viewer": "조회 사용자"}


def restrict_credentials(path):
    identity = subprocess.check_output(["whoami.exe", "/user", "/fo", "csv", "/nh"], text=True)
    (_, sid), = csv.reader(identity.splitlines(), skipinitialspace=True)
    subprocess.run(["icacls.exe", path, "/inheritance:r", "/grant:r", f"*{sid}:F"],
                   check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8240)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    package = args.package.resolve(strict=True)
    session = args.session.resolve()
    config = json.loads((package / ".ict-install.json").read_text(encoding="utf-8-sig"))
    if (config["version"], config["expected_bundle_id"]) != (VERSION, PIN):
        raise ValueError("Expected the installed v0.2.0 P0 release.")
    workspace = Path(config["model_workspace"]).resolve(strict=True)
    bundle = config["bundle"]
    manifest = (workspace / bundle).resolve(strict=True)
    if not manifest.is_relative_to(workspace):
        raise ValueError("Bundle must be in the installed workspace.")
    ict = package / ".ict-venv/Scripts/ict.exe"
    frontend = (package / "frontend/dist").resolve(strict=True)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind(("127.0.0.1", args.port))
    approot = session / "app"
    fixture_dir = session / "fixtures"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("ICT_")}
    environment.update(ICT_DEVICE="cpu", ICT_PRECISION="fp32",
                       OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    common = ["--app-root", str(approot)]
    origin = f"http://127.0.0.1:{args.port}"
    credentials = session / "local-credentials.json"
    if args.resume:
        if not (approot / "db/inspection.sqlite3").is_file():
            raise ValueError("Expected an initialized demo database for resuming.")
        if not credentials.is_file():
            raise ValueError("Expected isolated demo credentials.")
        if json.loads(credentials.read_text(encoding="utf-8"))["origin"] != origin:
            raise ValueError("Resume with the original loopback port.")
    else:
        session.mkdir()
        fixture_dir.mkdir()
        with ZipFile(args.fixtures) as archive:
            for name in ("synthetic-inspections.csv", "synthetic-inspections.xlsx"):
                (fixture_dir / name).write_bytes(archive.read(name))
        accounts = {role: {"username": f"demo-{role}", "displayName": display,
                           "password": secrets.token_urlsafe(30)}
                    for role, display in ROLES.items()}
        subprocess.run([ict, "app", "db", "upgrade", *common], env=environment, check=True)
        admin = accounts["admin"]
        subprocess.run(
            [ict, "app", "auth", "bootstrap-admin", *common, "--username", admin["username"],
             "--display-name", admin["displayName"], "--password-stdin"],
            input=(admin["password"] + "\n").encode("ascii"), env=environment, check=True,
        )

        credentials.touch(exist_ok=False)
        restrict_credentials(credentials)
        with credentials.open("w", encoding="utf-8") as output:
            json.dump({"origin": origin, "accounts": accounts}, output, ensure_ascii=False)

    with (session / "runtime.log").open("ab" if args.resume else "xb") as log:
        process = subprocess.Popen(
            [ict, "--workspace", workspace, "serve", "--bundle", bundle,
             "--expected-bundle-id", PIN, *common, "--frontend-dist", frontend,
             "--host", "127.0.0.1", "--port", str(args.port),
             "--torch-intraop-threads", "4", "--torch-interop-threads", "1",
             "--log-level", "warning"],
            env=environment, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:

            deadline = time.monotonic() + 260
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urllib.request.urlopen(origin + "/ready", timeout=2) as response:
                        if json.load(response)["status"] == "ready":
                            print("P0 ready on loopback.", flush=True)
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise RuntimeError("Isolated P0 did not reach readiness. See runtime.log.")
            if process.wait():
                raise RuntimeError("Isolated application exited with an error.")
        finally:
            if process.poll() is None:
                process.send_signal(signal.CTRL_BREAK_EVENT)
                process.wait(timeout=30)


if __name__ == "__main__":
    main()
