"""CLI boundary for image-only AI Hub ingestion and PreparedDataset creation."""

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError

from ..config.settings import Credentials, SetupError
from ..pipeline.model import PipelineError
from .image_acquisition import ImageAcquisition, ImageSelection
from .image_commands import configured_workspace, image_audit, image_prepare, inspect_views, object_prepare
from .ingestion import storage_error
from .model import DataError
from .providers import AIHubProvider

data_app = typer.Typer(help="Acquire, audit and prepare PCB images.", no_args_is_help=True)
data_app.command("audit")(image_audit)
data_app.command("prepare")(image_prepare)
data_app.command("prepare-objects")(object_prepare)
data_app.command("inspect-views")(inspect_views)


def provider_for(credentials: Credentials, environ: Mapping[str, str], *, prefer_native: bool = False) -> AIHubProvider:
    distribution = environ.get("ICT_WSL_DISTRIBUTION")
    native = prefer_native and distribution is None and shutil.which("curl.exe") is not None
    return AIHubProvider(
        credentials.values.get("AIHUB_API_KEY"), windows=os.name == "nt" and not native,
        distribution=distribution,
    )


def _fail(exc: Exception) -> NoReturn:
    if isinstance(exc, OSError):
        exc = storage_error(exc)
    elif isinstance(exc, (RuntimeError, ValueError)):
        exc = DataError("Cannot resolve dataset paths. Check the configured directories.")
    typer.echo(f"Dataset operation failed. {exc}", err=True)
    raise typer.Exit(code=1) from None


def _cancel() -> NoReturn:
    typer.echo("Dataset operation cancelled. Rerun the command to continue.", err=True)
    raise typer.Exit(code=130) from None


@data_app.callback()
def configure(
    ctx: typer.Context,
    selection: Annotated[Path | None, typer.Option(help="Pinned image-only acquisition JSON for download and extract.")] = None,
) -> None:
    if selection is None:
        return
    try:
        if ctx.invoked_subcommand not in {"download", "extract"}:
            raise ValueError
        ctx.obj = ImageSelection.model_validate_json(selection.read_bytes())
    except (OSError, ValidationError, ValueError):
        typer.echo("Invalid image acquisition options or selection.", err=True)
        raise typer.Exit(code=2) from None


@data_app.command(help="Preview or approve selected image archive transfers.")
def download(
    ctx: typer.Context,
    split: Annotated[str, typer.Option(help="Supplier train or validation split.")],
    approve: Annotated[bool, typer.Option("--approve-download", help="Authorize the listed AI Hub transfers.")] = False,
) -> None:
    _image_transfer(ctx, split, approve=approve)


@data_app.command(help="Extract verified image archives to the pinned release location.")
def extract(ctx: typer.Context, split: Annotated[str, typer.Option(help="Supplier train or validation split.")]) -> None:
    _image_transfer(ctx, split, extract=True)


def _split_option_error() -> NoReturn:
    typer.echo("Use data --selection FILE with download or extract --split train|validation.", err=True)
    raise typer.Exit(code=2)


def _image_transfer(ctx: typer.Context, split: str | None, *, extract: bool = False, approve: bool = False) -> None:
    import sys

    from ..config.storage import SetupFiles
    from .preprocessing.console import console_progress

    if split not in {"train", "validation"}:
        _split_option_error()
    selection = ctx.obj
    if not isinstance(selection, ImageSelection):
        _split_option_error()
    try:
        operation = ImageAcquisition(configured_workspace(ctx), selection, split)
    except DataError as exc:
        _fail(exc)
    except (SetupError, ValueError, OSError, RuntimeError):
        typer.echo("Invalid image acquisition configuration.", err=True)
        raise typer.Exit(code=2) from None
    progress = console_progress(f"{'Extract' if extract else 'Download'} {split}", file=sys.stderr)
    try:
        if extract:
            result = operation.extract(progress)
        else:
            credentials = SetupFiles.read(Path.cwd(), None).credentials(os.environ) if approve else Credentials()
            result = operation.download(provider_for(credentials, os.environ, prefer_native=True), approve, progress)
        typer.echo(json.dumps(result))
    except KeyboardInterrupt:
        _cancel()
    except (DataError, OSError, PipelineError, SetupError, ValueError, KeyError, TypeError) as exc:
        _fail(exc if isinstance(exc, (DataError, OSError, PipelineError)) else DataError("Invalid acquisition configuration or receipt."))
