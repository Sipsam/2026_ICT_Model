"""ICT commands for approved official assets and local training profiles."""

import json
import os
from pathlib import Path
from typing import Literal

import typer
import yaml

from ..config.storage import load_core_config
from ..config.settings import SetupError
from ..workspace import Workspace
from . import pretrained_assets as catalog
from .contracts import CheckpointConfig, TrainingError
from .registry import REGISTRY, AnomalyBackend, AnomalyModel, ClassificationBackend, DetectionBackend, DetectionModel

app = typer.Typer(help="List, stage, and verify official local V2 training assets.")


def _workspace(ctx: typer.Context) -> Workspace:
    root = Path.cwd()
    workspace, config = ctx.obj
    settings = load_core_config(root, config_path=config, environ=os.environ,
                                overrides={"workspace": workspace} if workspace is not None else {})
    return Workspace(root / settings.workspace if settings.workspace else root)


def _asset(asset_id: str) -> dict:
    asset = catalog.assets().get(asset_id)
    if asset is None:
        raise typer.BadParameter("Choose an asset ID from ict weights list.")
    return asset


@app.command("list")
def list_assets(ctx: typer.Context) -> None:
    """Show published metadata and local staging status without contacting publishers."""
    try:
        workspace = _workspace(ctx)
        for asset in catalog.assets().values():
            path = f"{catalog.ASSET_ROOT}/{asset['id']}"
            staged = workspace.path(f"{path}/asset.json").is_file()
            typer.echo(json.dumps({**asset, "workspace_path": path, "status": "staged" if staged else "missing"}))
    except (OSError, ValueError, SetupError):
        _error("Cannot inspect the configured Workspace.")


@app.command("fetch")
def fetch_asset(ctx: typer.Context, asset_id: str, approve_download: bool = False, dry_run: bool = False) -> None:
    """Stage one publisher asset after explicit download approval."""
    asset = _asset(asset_id)
    try:
        workspace = _workspace(ctx)
        path = f"{catalog.ASSET_ROOT}/{asset_id}"
        workspace.path(path, writable=True)
        if dry_run:
            typer.echo(json.dumps({**asset, "workspace_path": path}))
            return
        if not approve_download:
            raise TrainingError("Review publisher terms and pass --approve-download for this asset.")
        _, receipt = catalog.fetch(workspace, asset)
        typer.echo(json.dumps(receipt, indent=2))
    except TrainingError as exc:
        _error(str(exc))
    except (OSError, ValueError, RuntimeError, SetupError):
        _error("Asset staging failed. Check publisher access, network, Workspace, and available space.")


@app.command("verify")
def verify_asset(ctx: typer.Context, asset_id: str) -> None:
    """Recheck the locally staged archive and payload fingerprints."""
    asset = _asset(asset_id)
    try:
        _, receipt = catalog.verify(_workspace(ctx), asset)
        typer.echo(json.dumps(receipt, indent=2))
    except TrainingError as exc:
        _error(str(exc))
    except (OSError, ValueError, SetupError):
        _error("Cannot verify the staged asset and its receipt.")


def _profile_source(source: Path, directory: Path) -> str:
    try:
        return Path(os.path.relpath(source, directory.resolve())).as_posix()
    except ValueError:  # Windows volumes can differ.
        return source.as_posix()


@app.command("profile")
def training_profile(ctx: typer.Context, asset_id: str, template: Path, profile_dir: Path = Path("."),
                     stage: Literal["pilot", "full"] = "pilot") -> None:
    """Print a Pilot or Full profile using verified local assets. Save it under --profile-dir."""
    asset = _asset(asset_id)
    try:
        if asset["format"] == "imagefolder":
            raise TrainingError("Choose a model checkpoint asset for a training profile.")
        workspace = _workspace(ctx)
        source, receipt = catalog.verify(workspace, asset)
        backend = REGISTRY[asset["model"]]
        libraries = backend.versions()
        model = asset["model"]
        library = backend.library
        if isinstance(backend, AnomalyBackend) and model != AnomalyModel.EFFICIENTAD:
            library = "timm"
        checkpoint = CheckpointConfig(
            source=_profile_source(source, profile_dir), origin=asset["url"], revision=asset["revision"],
            sha256=receipt["local_sha256"], architecture=asset["architecture"], license=asset["license"],
            library_version=libraries[library], format=asset["format"],
            trusted_pickle=asset["format"] == "ultralytics_pickle",
        )
        updates = {"checkpoint": checkpoint}
        if isinstance(backend, ClassificationBackend):
            from .roi.config import read_profile

            config = read_profile(template)
            updates["initialization"] = "pretrained"
            config.train_cap(stage)
        elif isinstance(backend, DetectionBackend):
            from .detection.config import read_profile

            config = read_profile(template)
            updates["scale"] = asset["scale"]
            config.limits(stage)
        else:
            from .anomaly.config import AuxiliaryData, read_profile

            config = read_profile(template)
            if model in (AnomalyModel.EFFICIENTAD, AnomalyModel.DINOMALY):
                updates["scale"] = asset["scale"]
            if model == AnomalyModel.EFFICIENTAD:
                auxiliary = _asset("imagenette2")
                images, record = catalog.verify(workspace, auxiliary)
                updates["auxiliary"] = AuxiliaryData(
                    source=_profile_source(images, profile_dir), sha256=record["local_sha256"],
                    provenance=auxiliary["url"], license=auxiliary["license"],
                )
            config.limits(stage)
        config = type(config).model_validate({**config.model_dump(), **updates})
        if isinstance(backend, DetectionBackend):
            config = config.resolved(DetectionModel(model))
        elif isinstance(backend, AnomalyBackend):
            config = config.resolved(AnomalyModel(model))
        typer.echo(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True), sort_keys=False), nl=False)
    except TrainingError as exc:
        _error(str(exc))
    except (OSError, ValueError, SetupError):
        _error("Cannot generate the training profile from the supplied template and staged assets.")


def _error(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1) from None
