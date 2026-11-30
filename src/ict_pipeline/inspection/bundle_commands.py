"""CLI entry points for Architecture D bundle publication and serving."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated

import typer

from .contracts import VisualError
from .visual_commands import protect_visual_config, read_visual_config, visual_context

bundle_app = typer.Typer(help="Verify and inspect published Architecture D bundles.")


def _failed(exc: Exception, fallback: str) -> typer.Exit:
    typer.echo(exc.code if isinstance(exc, VisualError) else fallback, err=True)
    return typer.Exit(1)


def export_command(
    ctx: typer.Context,
    visual_config: Annotated[Path, typer.Option(help="Architecture D inspection configuration.")],
) -> None:
    """Verify a visual composition and publish its referenced model bundle."""
    try:
        from .bundle import export_bundle

        workspace, resources, credentials = visual_context(ctx)
        config = read_visual_config(workspace, credentials, visual_config)
        with redirect_stdout(sys.stderr):
            reference, manifest = export_bundle(workspace, config, resources)
        typer.echo(json.dumps({"bundle": reference, "bundle_id": manifest.bundle_id, "schema_version": 1}))
    except Exception as exc:
        raise _failed(exc, "bundle_export_failed") from None


def _read(ctx: typer.Context, reference: str, expected_id: str | None):
    from .bundle import verify_bundle

    workspace, _, credentials = visual_context(ctx)
    credentials.protect_path(reference, "Bundle manifest")
    with redirect_stdout(sys.stderr):
        manifest, _ = verify_bundle(workspace, reference, expected_id)
    protect_visual_config(credentials, manifest.config)
    return manifest


@bundle_app.command()
def verify(
    ctx: typer.Context, reference: str,
    expected_bundle_id: Annotated[str | None, typer.Option(help="Independently pinned bundle SHA-256.")] = None,
) -> None:
    """Check the manifest and referenced artifacts without initializing predictors."""
    try:
        manifest = _read(ctx, reference, expected_bundle_id)
        typer.echo(json.dumps({"bundle_id": manifest.bundle_id, "schema_version": manifest.schema_version,
                               "status": "verified"}))
    except Exception as exc:
        raise _failed(exc, "bundle_verification_failed") from None


@bundle_app.command()
def info(
    ctx: typer.Context, reference: str,
    expected_bundle_id: Annotated[str | None, typer.Option(help="Independently pinned bundle SHA-256.")] = None,
) -> None:
    """Print the verified local bundle manifest as JSON."""
    try:
        typer.echo(_read(ctx, reference, expected_bundle_id).model_dump_json(indent=2))
    except Exception as exc:
        raise _failed(exc, "bundle_verification_failed") from None


def serve_command(
    ctx: typer.Context,
    bundle: Annotated[str, typer.Option(help="Workspace-relative Architecture D bundle manifest.")],
    expected_bundle_id: Annotated[str | None, typer.Option(help="Independently pinned bundle SHA-256.")] = None,
    host: Annotated[str, typer.Option(help="HTTP bind address. Loopback by default.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    max_request_bytes: Annotated[int, typer.Option(min=1024, max=128 * 1024**2)] = 32 * 1024**2,
    max_batch_size: Annotated[int, typer.Option(min=1, max=32)] = 8,
    max_dimension: Annotated[int, typer.Option(min=1, max=25_000_000)] = 8192,
    log_level: Annotated[str, typer.Option(help="Uvicorn log level.")] = "info",
) -> None:
    """Serve one visual bundle with a single serialized inference worker."""
    try:
        import uvicorn

        from ..api.settings import is_loopback
        from ..api.visual_app import VisualUploadSettings, create_visual_app

        if log_level not in uvicorn.config.LOG_LEVELS:
            raise typer.BadParameter("Choose a Uvicorn log level.", param_hint="--log-level")
        workspace, resources, credentials = visual_context(ctx)
        credentials.protect_path(bundle, "Bundle manifest")
        limits = VisualUploadSettings(max_request_bytes=max_request_bytes, max_batch_size=max_batch_size,
                                      max_dimension=max_dimension)
        app = create_visual_app(workspace, bundle, resources, expected_id=expected_bundle_id, limits=limits,
                                loopback_only=is_loopback(host))
        uvicorn.run(app, host=host, port=port, workers=1, access_log=False, proxy_headers=False, lifespan="on",
                    log_level=log_level, limit_concurrency=32, timeout_keep_alive=5)
    except ImportError:
        raise _failed(VisualError("serving_runtime_unavailable", "configuration"), "") from None
    except typer.BadParameter:
        raise
    except Exception as exc:
        raise _failed(exc, "serve_failed") from None
