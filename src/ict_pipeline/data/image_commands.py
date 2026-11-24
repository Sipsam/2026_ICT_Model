"""CLI boundary for V2 image dataset audit and preparation."""

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from ..config.settings import SetupError
from ..config.storage import load_core_config
from ..workspace import Workspace
from .image_contracts import DatasetPolicy
from .image_dataset import audited_images, prepare_images
from .model import DataError
from .object_dataset import prepare_objects
from .prepared_dataset import PreparedDataset

IMAGE_COMMANDS = {"audit", "prepare", "prepare-objects", "inspect-views"}
PolicyPath = Annotated[Path, typer.Option(help="JSON source, label review and split policy.")]
AuditCache = Annotated[str | None, typer.Option(help="Verified audit cache directory relative to the Workspace.")]


def configured_workspace(ctx: typer.Context) -> Workspace:
    workspace_option, config = ctx.find_root().obj
    root = Path.cwd()
    settings = load_core_config(root, config_path=config, environ=os.environ,
                                overrides={"workspace": workspace_option} if workspace_option is not None else {})
    return Workspace(root / settings.workspace if settings.workspace is not None else root)


def _run(ctx: typer.Context, path: Path, *, prepare: bool = False, dry_run: bool = False,
         object_draft: tuple[str, float] | None = None, audit_cache: str | None = None,
         reuse_crops: str | None = None) -> None:
    try:
        workspace = configured_workspace(ctx)
        policy = DatasetPolicy.model_validate_json(path.read_bytes())
    except (SetupError, ValidationError, OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, ValidationError):
            message = exc.errors(include_input=False, include_context=False, include_url=False)[0]["msg"]
        else:
            message = str(exc) if isinstance(exc, SetupError) else "Check the Workspace and policy file."
        typer.echo(f"Invalid image dataset configuration. {message}", err=True)
        raise typer.Exit(code=2) from None
    try:
        if object_draft is not None:
            payload = prepare_objects(workspace, policy, *object_draft, audit_cache=audit_cache, reuse_crops=reuse_crops)
        else:
            audit = audited_images(workspace, policy, audit_cache)
            if audit.report["publication_blockers"]:
                typer.echo(json.dumps(audit.report, indent=2, allow_nan=False))
                raise DataError("Resolve the publication blockers in the audit result.")
            payload = prepare_images(workspace, audit, dry_run=dry_run) if prepare else {
                **audit.report, **({"audit_cache_reused": audit.cache_reused} if audit_cache is not None else {}),
            }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    except DataError as exc:
        typer.echo(f"Image dataset operation failed. {exc}", err=True)
        raise typer.Exit(code=1) from None
    except ImportError:
        typer.echo("Image dataset operations require Pillow from the preprocess extra.", err=True)
        raise typer.Exit(code=1) from None
    except ValidationError as exc:
        message = exc.errors(include_input=False, include_context=False, include_url=False)[0]["msg"]
        typer.echo(f"Image dataset validation failed. {message}", err=True)
        raise typer.Exit(code=1) from None
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        typer.echo("Image dataset operation failed. Check input paths, artifact integrity and storage.", err=True)
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        typer.echo("Image dataset operation interrupted.", err=True)
        raise typer.Exit(code=130) from None


def image_audit(ctx: typer.Context, policy: PolicyPath, audit_cache: AuditCache = None) -> None:
    """Audit image inputs and preview their group-aware assignment."""
    _run(ctx, policy, audit_cache=audit_cache)


def image_prepare(ctx: typer.Context, policy: PolicyPath, dry_run: bool = False, audit_cache: AuditCache = None) -> None:
    """Validate and publish an immutable V2 image dataset revision."""
    _run(ctx, policy, prepare=True, dry_run=dry_run, audit_cache=audit_cache)


def object_prepare(
    ctx: typer.Context, policy: PolicyPath,
    out: Annotated[str, typer.Option(help="Fresh Workspace-relative directory under data/interim/.")],
    validation_fraction: Annotated[float, typer.Option(help="Requested research validation fraction.")] = 0.2,
    audit_cache: AuditCache = None,
    reuse_crops: Annotated[str | None, typer.Option(help="Verified prior draft containing reusable RGB crops.")] = None,
) -> None:
    """Prepare component crops and an experimental group-isolated split."""
    _run(ctx, policy, object_draft=(out, validation_fraction), audit_cache=audit_cache, reuse_crops=reuse_crops)


def inspect_views(
    ctx: typer.Context,
    draft: Annotated[str, typer.Option(help="Existing Workspace-relative object draft under data/interim/.")],
    sample: Annotated[int, typer.Option(min=0, help="Number of image pairs and their crops to hash-check.")] = 0,
    expected_id: Annotated[str | None, typer.Option(help="Require this Prepared Dataset identity.")] = None,
) -> None:
    """Validate Architecture D views and report research eligibility without rebuilding data."""
    try:
        dataset = PreparedDataset(configured_workspace(ctx), draft, expected_identity=expected_id)
        result = {**dataset.summary(), "sample_verification": dataset.verify_sample(sample)}
        typer.echo(json.dumps(result, indent=2, allow_nan=False))
    except (DataError, SetupError) as exc:
        typer.echo(f"Prepared Dataset inspection failed. {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (ValidationError, OSError, ValueError, KeyError, TypeError, RuntimeError):
        typer.echo("Prepared Dataset inspection failed. Check Workspace paths and draft integrity.", err=True)
        raise typer.Exit(code=1) from None
