"""Local application database commands, loaded without optional backends."""

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)
db_app = typer.Typer(no_args_is_help=True)
app.add_typer(db_app, name="db")
auth_app = typer.Typer(no_args_is_help=True)
app.add_typer(auth_app, name="auth")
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


@auth_app.command("bootstrap-admin")
def bootstrap_admin(
    app_root: Root,
    username: Annotated[str, typer.Option("--username")],
    display_name: Annotated[str, typer.Option("--display-name")],
    password_stdin: Annotated[bool, typer.Option("--password-stdin", help="Read one secret line from a private pipe.")] = False,
):
    """Create the first administrator while the application is stopped."""
    from pydantic import ValidationError
    from sqlalchemy import select

    from ..api.errors import APIError
    from ..workspace import new_run_id
    from .accounts import Registration, create_account
    from .db.models import user
    from .db.session import Database, root_lock
    from .db_error import display_error
    from .settings import AppSettings

    db = None
    try:
        settings = AppSettings.load(app_root)
        settings.ensure_layout()
        with root_lock(settings):
            db = Database(settings)
            db.ready()
            with db.transaction() as conn:
                exists = conn.scalar(select(user.c.id).where(user.c.role == "admin").limit(1))
            if exists:
                typer.echo("An administrator already exists.")
                return
            if password_stdin:
                if sys.stdin.isatty():
                    raise ValueError("Use a private pipe with --password-stdin.")
                password = sys.stdin.readline(130).removesuffix("\n")
            else:
                if not sys.stdin.isatty():
                    raise ValueError("Use an interactive terminal or --password-stdin.")
                password = typer.prompt("Administrator password", hide_input=True, confirmation_prompt=True)
            payload = Registration(username=username, display_name=display_name, password=password)
            create_account(db, payload, new_run_id(), bootstrap=True)
            typer.echo("Administrator created.")
    except (ValidationError, APIError):
        typer.echo("Use an available username, a display name and a password of 15 to 128 characters.", err=True)
        raise typer.Exit(1) from None
    except Exception as exc:
        typer.echo(display_error(exc), err=True)
        raise typer.Exit(1) from None
    finally:
        if db is not None:
            db.engine.dispose()
