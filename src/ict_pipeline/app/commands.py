"""Local application database commands, loaded without optional backends."""

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)
db_app = typer.Typer(no_args_is_help=True)
app.add_typer(db_app, name="db")
Root = Annotated[Path, typer.Option("--app-root", help="Absolute local application data root.")]


@db_app.command("upgrade")
def upgrade(app_root: Root):
    """Initialize or upgrade the persistent inspection database."""
    from .settings import AppSettings

    db = None
    try:
        from .db.session import Database, root_lock

        settings = AppSettings.load(app_root)
        settings.ensure_layout()
        with root_lock(settings):
            db = Database(settings)
            typer.echo(json.dumps({"revision": db.upgrade()}))
    except Exception as exc:
        from .db_error import display_error

        typer.echo(display_error(exc), err=True)
        raise typer.Exit(1) from None
    finally:
        if db is not None:
            db.engine.dispose()


@db_app.command("status")
def status(app_root: Root):
    """Report the installed revision and expected application revision."""
    from .settings import AppSettings

    db = None
    try:
        from .db.session import Database

        settings = AppSettings.load(app_root)
        settings.verify_storage_paths()
        db = Database(settings)
        revision, head = db.revisions()
        typer.echo(json.dumps({"revision": revision, "head": head, "ready": revision == head}))
    except Exception as exc:
        from .db_error import display_error

        typer.echo(display_error(exc), err=True)
        raise typer.Exit(1) from None
    finally:
        if db is not None:
            db.engine.dispose()


@app.command("config")
def config(app_root: Root):
    """Show the local application configuration and managed directories."""
    from .settings import AppSettings

    try:
        settings = AppSettings.load(app_root)
    except ValueError as exc:
        from .db_error import display_error

        typer.echo(display_error(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps({**settings.model_dump(mode="json"), "database": str(settings.database),
                           "images": str(settings.root / "images"), "staging": str(settings.root / "staging"),
                           "access": "loopback"}))


@app.command("storage-check")
def storage_check(app_root: Root):
    """Report unreferenced managed images and interrupted image writes."""
    from .settings import AppSettings

    db = None
    try:
        from sqlalchemy import select

        from .db.models import image
        from .db.session import Database, root_lock
        from .storage import Storage

        settings = AppSettings.load(app_root)
        settings.verify_storage_paths()
        with root_lock(settings):
            db = Database(settings)
            db.ready()
            with db.transaction() as conn:
                referenced = set(conn.scalars(select(image.c.storage_key)))
            images = Storage(settings.root).image_inventory()
            typer.echo(json.dumps({"unreferenced_images": sorted(images - referenced),
                                   "missing_images": sorted(referenced - images),
                                   "pending_image_writes": sorted(
                                       path.name for path in (settings.root / "images").glob(".pending-*"))}))
    except Exception as exc:
        from .db_error import display_error

        typer.echo(display_error(exc), err=True)
        raise typer.Exit(1) from None
    finally:
        if db is not None:
            db.engine.dispose()
