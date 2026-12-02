"""Build a Windows PoC delivery from the current source and a stamped Vite build."""

import argparse
import json
import os
import subprocess
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_application import ROOT, frontend_source_id
from prepare_demo_records import generate

from ict_pipeline.inspection.distribution import read_distribution
from ict_pipeline.inspection.portable import file_record
from ict_pipeline.workspace import fingerprint_path

BOOTSTRAP = (
    "setup.ps1", "setup.bat", "start.ps1", "start.bat", "scripts/prepare_application.py",
    "configs/application/windows-cpu.txt", "docs/licenses.md", "docs/step17/installation.md",
)
REPORTS = ("benchmark.pdf", "manual.pdf", "requirement-acceptance.md")


def checksums(paths):
    return {name: file_record(path).model_dump(mode="json") for name, path in sorted(paths.items())}


def sum_file(records):
    return "".join(f"{record['sha256']}  {name}\n" for name, record in records.items())


def publish_zip(destination, files):
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("SHA256SUMS.txt", sum_file(checksums(files)))
    with ZipFile(destination) as archive:
        if set(archive.namelist()) != {*files, "SHA256SUMS.txt"} or archive.testzip() is not None:
            raise ValueError("Application ZIP failed its inventory or CRC check.")


def build_wheel(output):
    subprocess.run((sys.executable, "-m", "pip", "wheel", "--no-deps",
                    "--no-build-isolation", "--wheel-dir", str(output), str(ROOT)), check=True, cwd=ROOT)
    (wheel,) = output.glob("ict_pipeline-*.whl")
    sources = {p.relative_to(ROOT / "src").as_posix(): p for p in (ROOT / "src" / "ict_pipeline").rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    with ZipFile(wheel) as archive:
        shipped = {name for name in archive.namelist() if name.startswith("ict_pipeline/")}
        if shipped != sources.keys() or any(archive.read(name) != path.read_bytes() for name, path in sources.items()):
            raise ValueError("Wheel differs from the current source or packaged resources.")
    return wheel


def package(output, frontend, demo_end_date=None):
    release = read_distribution(ROOT / "src" / "ict_pipeline" / "inspection" / "default-bundle.json")
    receipt = frontend.parent / "ict-build.json"
    build = json.loads(receipt.read_text(encoding="utf-8"))
    if build["dist"] != fingerprint_path(frontend):
        raise ValueError("Frontend differs from its build receipt.")
    if build["source"] != frontend_source_id(ROOT / "frontend"):
        raise ValueError("Frontend receipt differs from the current source.")
    if any(not (output / name).is_file() for name in REPORTS):
        raise ValueError("Generate the report, manual and acceptance matrix in the output directory first.")
    tag = f"ict-application-{version('ict-pipeline')}-windows-cpu"
    install_zip = output / f"{tag}.zip"
    editable_zip = output / "ict-report-sources.zip"
    demo_zip = output / "ict-demo-synthetic.zip"
    with TemporaryDirectory(prefix=".ict-delivery-", dir=output) as directory:
        stage = Path(directory)
        wheel = build_wheel(stage)
        files = {name: ROOT / name for name in BOOTSTRAP}
        files["frontend/ict-build.json"] = receipt
        files["docs/step17/manual.pdf"] = output / "manual.pdf"
        files[f"packages/{wheel.name}"] = wheel
        files.update({f"frontend/dist/{p.relative_to(frontend).as_posix()}": p
                      for p in frontend.rglob("*") if p.is_file()})
        source = ROOT / "docs" / "step17"
        editable = {p.relative_to(ROOT).as_posix(): p for p in (
            source / "benchmark.html", source / "manual.html", source / "report-style.css",
            ROOT / "docs" / "step23-demo.md", ROOT / "scripts" / "prepare_demo_records.py",
            *sorted((source / "screens").glob("*.jpg")),
        )}
        publish_zip(stage / install_zip.name, files)
        publish_zip(stage / editable_zip.name, editable)
        built = [wheel, stage / install_zip.name, stage / editable_zip.name]
        if demo_end_date is not None:
            samples = stage / "demo"
            generate(samples, demo_end_date)
            demo_files = {p.name: p for p in samples.iterdir()}
            demo_files["step23-demo.md"] = ROOT / "docs" / "step23-demo.md"
            publish_zip(stage / demo_zip.name, demo_files)
            built.append(stage / demo_zip.name)
        if any((output / path.name).exists() for path in built) or any(
            (output / name).exists() for name in ("release-inventory.json", "SHA256SUMS.txt")
        ):
            raise FileExistsError("A release artifact already exists in the output directory.")
        for path in built:
            os.link(path, output / path.name)
    paths = [*(output / path.name for path in built), *(output / name for name in REPORTS)]
    records = checksums({path.name: path for path in paths})
    inventory = {
        "application_version": release.application_version,
        "source_commit": subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip(),
        "model_bundle_id": release.expected_bundle_id,
        "model_archive": release.archive.model_dump(mode="json"),
        "frontend": build,
        "files": records,
        "purposes": {
            wheel.name: "Current Python application, migration, and default model pin",
            install_zip.name: "Windows CPU installer, prebuilt React frontend, launcher and manual",
            editable_zip.name: "Editable Korean benchmark and manual, stylesheet and synthetic screenshots",
            "benchmark.pdf": "Korean benchmark report",
            "manual.pdf": "Korean five-page PoC manual",
            "requirement-acceptance.md": "Task 2 requirements and verification evidence",
        },
    }
    inventory_path = output / "release-inventory.json"
    if demo_end_date is not None:
        inventory["purposes"][demo_zip.name] = "Synthetic CSV and XLSX demo records and invalid examples"
    with inventory_path.open("x", encoding="utf-8") as stream:
        json.dump(inventory, stream, indent=2)
        stream.write("\n")
    records.update(checksums({inventory_path.name: inventory_path}))
    with (output / "SHA256SUMS.txt").open("x", encoding="ascii") as stream:
        stream.write(sum_file(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--demo-end-date", type=date.fromisoformat)
    options = parser.parse_args()
    package(options.output.resolve(), options.frontend.resolve(), options.demo_end_date)
