"""Run the real loopback app with deterministic synthetic predictors, or inspect test workbook files."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook, load_workbook


def serve(port, frontend_dist=None):
    import uvicorn
    from pytest import MonkeyPatch

    from ict_pipeline.app.db.models import submission
    from ict_pipeline.app.db.session import Database
    from ict_pipeline.app.schemas import now
    from ict_pipeline.app.settings import AppSettings

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from auth_fixtures import seed_admin
    from test_visual_api import make_visual_fixture

    with TemporaryDirectory(prefix="ict-browser-") as root, MonkeyPatch.context() as patch:
        root = Path(root)
        settings = AppSettings(root=root / "app")
        settings.ensure_layout()
        db = Database(settings)
        db.upgrade()
        seed_admin(db)
        if frontend_dist is not None:
            # Simulate persisted work left by a stopped process. The real lifespan recovers it.
            with db.transaction(write=True) as connection:
                connection.execute(submission.insert().values(
                    id="85e57c71-b482-4ccf-b204-8b84d48bcb9d", idempotency_key="interrupted-fixture",
                    request_sha256="a" * 64, state="running", item_count=1,
                    completed_count=0, created_at=now(), updated_at=now(), result_json="[]",
                ))
        db.engine.dispose()
        app, _, _, _ = make_visual_fixture(root, patch, capture_delay=3)(settings, frontend_dist)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def workbook(path, stamp):
    book = Workbook()
    book.active.title = "Readme"
    book.active.append(["Note"])
    book.active.append(["Synthetic fixture"])
    data = book.create_sheet("Inspection")
    data.append(["Part", "Time", "Stage", "Verdict", "Type", "Source"])
    data.append(["PCB", stamp, "SMT", "NG", "BRIDGE", "xlsx-1"])
    book.save(path)
    book.close()


def records(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))
    book = load_workbook(path, read_only=True)
    try:
        rows = iter(book["Inspections"].values)
        header = next(rows)
        return [dict(zip(header, row, strict=True)) for row in rows]
    finally:
        book.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("serve", "image", "xlsx", "records"))
    parser.add_argument("target")
    parser.add_argument("stamp", nargs="?")
    parser.add_argument("--frontend-dist", type=Path)
    args = parser.parse_args()
    if args.action == "serve":
        serve(int(args.target), args.frontend_dist)
        return
    path = Path(args.target)
    if args.action == "image":
        from PIL import Image

        Image.new("RGB", (12, 8)).save(path, format="PNG")
    elif args.action == "xlsx":
        workbook(path, args.stamp)
    else:
        print(json.dumps(records(path), ensure_ascii=True))


if __name__ == "__main__":
    main()
