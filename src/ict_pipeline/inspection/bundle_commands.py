"""CLI entry points for Architecture D bundle publication and serving."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import monotonic
from typing import Annotated

import typer

from .contracts import VisualError
from .visual_commands import protect_visual_config, read_visual_config, visual_context

bundle_app = typer.Typer(help="Verify and inspect published Architecture D bundles.")


def _failed(exc: Exception, fallback: str) -> typer.Exit:
    typer.echo(exc.code if isinstance(exc, VisualError) else fallback, err=True)
    if isinstance(exc, VisualError) and exc.code == "default_bundle_missing":
        typer.echo("Install the default with ict bundle install <path-to-archive> in the same Workspace.", err=True)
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
    from .bundle_selection import verify_selected_bundle

    workspace, _, credentials = visual_context(ctx)
    credentials.protect_path(reference, "Bundle manifest")
    with redirect_stdout(sys.stderr):
        manifest = verify_selected_bundle(workspace, reference, expected_id)
    if hasattr(manifest.config, "draft"):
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


@bundle_app.command("runtime-profile")
def probe_runtime(device: Annotated[str, typer.Option()] = "cpu") -> None:
    """Print an exact runtime profile after exercising its compiled operators."""
    try:
        from .portable_predictors import runtime_profile

        with redirect_stdout(sys.stderr):
            profile = runtime_profile(device)
        typer.echo(profile.model_dump_json(indent=2))
    except Exception as exc:
        raise _failed(exc, "unsupported_portable_runtime") from None


@bundle_app.command("export-portable")
def portable_export(
    ctx: typer.Context, reference: str,
    expected_bundle_id: Annotated[str, typer.Option(help="Independently pinned Research Bundle ID.")],
    runtime_profile: Annotated[list[Path], typer.Option(help="Verified runtime-profile JSON, repeatable.")],
) -> None:
    """Verify a Research Bundle and export its selected models and runtime contracts."""
    try:
        from .portable import RuntimeProfile, export_portable, read_small

        workspace, _, credentials = visual_context(ctx)
        credentials.protect_path(reference, "Research Bundle manifest")
        profiles = tuple(RuntimeProfile.model_validate_json(read_small(path)) for path in runtime_profile)
        with redirect_stdout(sys.stderr):
            root, manifest = export_portable(workspace, reference, expected_bundle_id, profiles)
        typer.echo(json.dumps({"bundle": (root / "portable.json").relative_to(workspace.root).as_posix(),
                               "bundle_id": manifest.portable_id}))
    except Exception as exc:
        raise _failed(exc, "portable_export_failed") from None


@bundle_app.command("archive")
def archive_bundle(
    ctx: typer.Context, reference: str,
    expected_bundle_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Write a new ZIP from a verified portable bundle and print its inventory."""
    try:
        from ..workspace import Workspace
        from .distribution import create_archive
        from .portable import PortableError, portable_reference

        workspace, _, credentials = visual_context(ctx)
        for value in (reference, str(output)):
            credentials.protect_path(value, "Artifact path")
        root = portable_reference(workspace, reference)
        if root is None or root.name != expected_bundle_id:
            raise PortableError("invalid_portable_reference")
        dest = Workspace(output.absolute().parent).path(output.name, writable=True)
        typer.echo(json.dumps(create_archive(root, expected_bundle_id, dest), indent=2))
    except Exception as exc:
        raise _failed(exc, "portable_archive_failed") from None


@bundle_app.command("install")
def install_bundle(ctx: typer.Context, archive: Path, distribution: Annotated[Path | None, typer.Option()] = None):
    """Verify and install a local ZIP using a trusted Distribution Manifest."""
    try:
        from .distribution import DEFAULT_DISTRIBUTION, install_archive, read_distribution

        workspace, _, credentials = visual_context(ctx)
        credentials.protect_path(str(archive), "Local archive")
        root, manifest = install_archive(workspace, read_distribution(distribution or DEFAULT_DISTRIBUTION), archive)
        typer.echo(json.dumps({"bundle": (root / "portable.json").relative_to(workspace.root).as_posix(),
                               "bundle_id": manifest.portable_id}))
    except Exception as exc:
        raise _failed(exc, "portable_install_failed") from None


@bundle_app.command("download")
def download_bundle(
    ctx: typer.Context, provider: Annotated[str, typer.Option(help="github or drive")],
    distribution: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Download and install a pinned bundle from a configured provider."""
    try:
        from .distribution import DEFAULT_DISTRIBUTION, download_install, read_distribution

        if provider not in ("github", "drive"):
            raise typer.BadParameter("Choose github or drive.", param_hint="--provider")
        workspace, _, _ = visual_context(ctx)
        last = 0.

        def progress(done: int, total: int):
            nonlocal last
            now = monotonic()
            if done == total or now - last >= 2:
                typer.echo(f"Download {done:,}/{total:,} bytes", err=True)
                last = now

        root, manifest = download_install(
            workspace, read_distribution(distribution or DEFAULT_DISTRIBUTION), provider, progress,
        )
        typer.echo(json.dumps({"bundle": (root / "portable.json").relative_to(workspace.root).as_posix(),
                               "bundle_id": manifest.portable_id}))
    except typer.BadParameter:
        raise
    except Exception as exc:
        raise _failed(exc, "portable_download_failed") from None


@bundle_app.command("resolve-default")
def resolve_default_command(ctx: typer.Context) -> None:
    """Print the reference and trusted ID of the installed default model."""
    try:
        from .distribution import resolve_default

        workspace, _, _ = visual_context(ctx)
        reference, expected_id = resolve_default(workspace)
        typer.echo(json.dumps({"bundle": reference, "bundle_id": expected_id}))
    except Exception as exc:
        raise _failed(exc, "default_bundle_resolution_failed") from None


def serve_command(
    ctx: typer.Context,
    bundle: Annotated[str | None, typer.Option(help="Workspace-relative bundle manifest. Defaults to installed P0.")] = None,
    expected_bundle_id: Annotated[str | None, typer.Option(help="Independently pinned bundle SHA-256.")] = None,
    host: Annotated[str, typer.Option(help="HTTP bind address. Loopback by default.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    max_request_bytes: Annotated[int, typer.Option(min=1024, max=128 * 1024**2)] = 32 * 1024**2,
    max_batch_size: Annotated[int, typer.Option(min=1, max=32)] = 8,
    max_dimension: Annotated[int, typer.Option(min=1, max=25_000_000)] = 8192,
    app_root: Annotated[Path | None, typer.Option(help="Absolute root enabling the local inspection application.")] = None,
    frontend_dist: Annotated[Path | None, typer.Option(help="Absolute Vite build root. Requires --app-root.")] = None,
    log_level: Annotated[str, typer.Option(help="Uvicorn log level.")] = "info",
    public_host: Annotated[str | None, typer.Option(help="Public HTTPS DNS name for reverse proxy mode.")] = None,
    proxy_token_file: Annotated[Path | None, typer.Option(help="Private reverse proxy token file.")] = None,
    torch_intraop_threads: Annotated[int | None, typer.Option(min=1, help="PyTorch intra-op CPU threads.")] = None,
    torch_interop_threads: Annotated[int | None, typer.Option(min=1, help="PyTorch inter-op CPU threads.")] = None,
) -> None:
    """Serve one visual bundle with a single serialized inference worker."""
    try:
        import uvicorn

        from ..api.settings import ReverseProxySettings, is_loopback
        from ..api.visual_app import VisualUploadSettings, create_visual_app
        from ..app.frontend import FrontendBuildError

        if log_level not in uvicorn.config.LOG_LEVELS:
            raise typer.BadParameter("Choose a Uvicorn log level.", param_hint="--log-level")
        if frontend_dist is not None and app_root is None:
            raise typer.BadParameter("--frontend-dist requires --app-root.", param_hint="--frontend-dist")
        reverse_proxy = None
        if public_host is not None or proxy_token_file is not None:
            if public_host is None or proxy_token_file is None or app_root is None or host != "127.0.0.1":
                raise typer.BadParameter("Use --public-host with --proxy-token-file, --app-root and a 127.0.0.1 bind.")
            try:
                reverse_proxy = ReverseProxySettings.from_file(public_host, proxy_token_file)
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from None
        workspace, resources, credentials = visual_context(ctx)
        if bundle is None and expected_bundle_id is not None:
            raise typer.BadParameter("--expected-bundle-id requires --bundle.")
        if bundle is None and app_root is None:
            from .distribution import resolve_default

            bundle, expected_bundle_id = resolve_default(workspace)
        if bundle is not None:
            credentials.protect_path(bundle, "Bundle manifest")
        limits = VisualUploadSettings(max_request_bytes=max_request_bytes, max_batch_size=max_batch_size,
                                      max_dimension=max_dimension)
        settings = None
        if app_root is not None:
            from ..app.settings import AppSettings

            if not is_loopback(host):
                raise typer.BadParameter("The inspection application requires a loopback host.", param_hint="--host")
            settings = AppSettings.load(app_root)
        try:
            app = create_visual_app(workspace, bundle, resources, expected_id=expected_bundle_id, limits=limits,
                                    loopback_only=is_loopback(host), app_settings=settings, frontend_dist=frontend_dist,
                                    reverse_proxy=reverse_proxy)
        except FrontendBuildError as exc:
            raise typer.BadParameter(str(exc), param_hint="--frontend-dist") from None
        if torch_intraop_threads is not None or torch_interop_threads is not None:
            import torch

            if torch_interop_threads is not None:
                torch.set_num_interop_threads(torch_interop_threads)
            if torch_intraop_threads is not None:
                torch.set_num_threads(torch_intraop_threads)
            typer.echo(f"PyTorch CPU threads: intra-op={torch.get_num_threads()}, "
                       f"inter-op={torch.get_num_interop_threads()}", err=True)
        uvicorn.run(app, host=host, port=port, workers=1, access_log=False, proxy_headers=False, lifespan="on",
                    log_level=log_level, limit_concurrency=32, timeout_keep_alive=5)
    except ImportError:
        raise _failed(VisualError("serving_runtime_unavailable", "configuration"), "") from None
    except typer.BadParameter:
        raise
    except Exception as exc:
        raise _failed(exc, "serve_failed") from None
