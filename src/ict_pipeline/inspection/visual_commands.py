"""CLI boundary and opt-in publication for original-image visual inspection."""

import json
import os
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from ..config.settings import read_yaml_mapping
from ..config.storage import SetupFiles, load_core_config
from ..data.preprocessing.common import require_separate_output
from ..data.preprocessing.console import fresh_output
from ..workspace import Workspace, atomic_write_json, new_run_id
from .contracts import VisualError
from .visual_config import VisualConfig


def visual_context(ctx):
    root = Path.cwd()
    workspace_option, core_path = ctx.obj
    core = load_core_config(root, config_path=core_path, environ=os.environ,
                            overrides={"workspace": workspace_option} if workspace_option else {})
    return (Workspace(root / core.workspace if core.workspace else root), core.resources,
            SetupFiles.read(root, None).credentials(os.environ))


def read_visual_config(workspace, credentials, reference: Path) -> VisualConfig:
    path = reference if reference.is_absolute() else workspace.path(reference.as_posix())
    credentials.protect_path(str(path), "Inspection configuration")
    config = VisualConfig.model_validate_json(json.dumps(read_yaml_mapping(path.read_text(encoding="utf-8-sig"))))
    protect_visual_config(credentials, config)
    return config


def protect_visual_config(credentials, config: VisualConfig):
    credentials.protect_path(config.draft, "Inspection dataset")
    for value in (config.profile.coverage_reference, config.fusion.threshold_source, *config.profile.accepted_domains):
        if value is not None:
            credentials.protect_path(value, "Inspection input")
    for source in (config.detector, config.classifier, config.anomaly):
        for item in (source.run, source.calibration.reference if source.calibration else None,
                     source.policy.reference if source.policy else None):
            if item is not None:
                credentials.protect_path(item, "Inspection artifact")


def inspect_command(
    ctx: typer.Context,
    images: Annotated[list[Path], typer.Argument(help="One or more local JPEG or PNG images.")],
    visual_config: Annotated[Path | None, typer.Option(help="Visual inspection composition YAML.")] = None,
    bundle: Annotated[str | None, typer.Option(help="Workspace-relative verified bundle manifest.")] = None,
    expected_bundle_id: Annotated[str | None, typer.Option(help="Independently pinned bundle SHA-256.")] = None,
    request_id: Annotated[str | None, typer.Option(help="Identifier for a single image.")] = None,
    domain: Annotated[str | None, typer.Option(help="Declared inspection domain.")] = None,
    visual_output: Annotated[str | None, typer.Option(help="Workspace outputs/ directory for results.")] = None,
    visualize: Annotated[bool, typer.Option(help="Save overlay and heatmaps with --visual-output.")] = False,
) -> None:
    """Inspect original images with one loaded visual composition."""
    if visual_config is not None and bundle is not None:
        raise typer.BadParameter("Choose at most one of --visual-config and --bundle.")
    if expected_bundle_id is not None and bundle is None:
        raise typer.BadParameter("--expected-bundle-id requires --bundle.")
    if request_id is not None and len(images) != 1:
        raise typer.BadParameter("--request-id requires a single image.")
    code = run_visual(ctx, images, visual_config, request_id, domain, visual_output, visualize,
                      bundle=bundle, expected_id=expected_bundle_id)
    if code:
        raise typer.Exit(code)


def run_visual(ctx: typer.Context, images: list[Path], reference: Path | None, request_id: str | None,
               domain: str | None, output: str | None, visualize: bool, *, bundle: str | None = None,
               expected_id: str | None = None) -> int:
    try:
        from .visual import VisualInspector

        if visualize and output is None:
            raise VisualError("visualization_requires_output", "configuration")
        workspace, resources, credentials = visual_context(ctx)
        for value in (request_id, domain, bundle, *(str(image) for image in images)):
            if value is not None:
                credentials.protect_path(value, "Inspection input")
        if output is not None:
            if not output.startswith("outputs/"):
                raise VisualError("invalid_output_path", "publication")
            credentials.protect_path(output, "Inspection output")
        with redirect_stdout(sys.stderr):
            if bundle is None and reference is None:
                from .distribution import resolve_default

                bundle, expected_id = resolve_default(workspace)
            if bundle is None:
                assert reference is not None
                config = read_visual_config(workspace, credentials, reference)
                manifest = None
                inspector = VisualInspector.load(workspace, config, resources)
            else:
                from .bundle_selection import load_selected_bundle

                manifest, inspector = load_selected_bundle(
                    workspace, bundle, resources, expected_id,
                    check_research_config=lambda config: protect_visual_config(credentials, config),
                )
            bundle_id = manifest.bundle_id if manifest else None
            records = [
                _inspect_one(inspector, workspace, image, request_id, domain, output, visualize, bundle_id)
                for image in images
            ]
        payload = records[0] if len(records) == 1 else {"schema_version": 1, "items": records}
        typer.echo(json.dumps(payload, allow_nan=False))
        return int(any(record["execution"] != "complete" for record in records))
    except VisualError as exc:
        failure = {"stage": exc.stage, "code": exc.code}
        if exc.code == "default_bundle_missing":
            typer.echo("Install the default with ict bundle install <path-to-archive> in the same Workspace.", err=True)
    except ImportError:
        failure = {"stage": "configuration", "code": "required_runtime_unavailable"}
    except KeyboardInterrupt:
        return 130
    except Exception:
        failure = {"stage": "configuration_or_publication", "code": "inspection_setup_failed"}
    typer.echo(json.dumps(_failed_record(failure)))
    return 1


def _failed_record(failure: dict[str, str]) -> dict:
    return {"schema_version": 1, "state": "inference_failed", "execution": "failed", "failures": [failure]}


def _inspect_one(inspector, workspace: Workspace, image: Path, request_id: str | None, domain: str | None,
                 output: str | None, visualize: bool, bundle_id: str | None) -> dict:
    from .visual import _failure

    try:
        source = image if image.is_absolute() else workspace.path(image.as_posix())
    except (ValueError, OSError, RuntimeError):
        return _failed_record({"stage": "input", "code": "invalid_image_path"})
    folder = None
    if output is not None:
        folder = workspace.path(f"{output}/{new_run_id()}", writable=True)
        config = inspector.config
        if isinstance(config, VisualConfig):
            for run in (config.detector.run, config.classifier.run, config.anomaly.run):
                require_separate_output(workspace.path(run), folder)
        else:
            from .portable import PORTABLE_ROOT

            require_separate_output(workspace.path(PORTABLE_ROOT), folder)
    result = inspector.inspect(source, new_run_id() if request_id is None else request_id,
                               domain=domain, heatmaps=visualize)
    if bundle_id is not None:
        result.record["bundle_id"] = bundle_id
    if folder is None:
        return result.record
    try:
        published = replace(result, record=deepcopy(result.record))
        with fresh_output(folder, source) as working:
            if visualize and published.pixels is not None:
                _visualizations(published, working)
            atomic_write_json(working / "inspection.json", published.record)
    except Exception as exc:
        result.record["failures"].append(_failure("publication", exc, "publication_failed"))
        if result.record["execution"] == "complete":
            result.record["execution"] = "incomplete"
        return result.record
    typer.echo(f"Inspection artifacts published under {folder.relative_to(workspace.root).as_posix()}.", err=True)
    return published.record


def _visualizations(result, folder: Path):
    import numpy as np
    from PIL import Image, ImageDraw

    from .visual_geometry import place_map

    pixels, record = result.pixels, result.record
    overlay = pixels.copy()
    draw = ImageDraw.Draw(overlay)
    for item in record["objects"]:
        state = item["decision"]["state"]
        box = item["roi"]["validated_box"]
        color = {"normal": "green", "defective": "red", "review_required": "orange", "inference_failed": "magenta"}[state]
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], box[1]), item["decision"]["defect_type"] or state, fill=color)
    overlay.save(folder / "boxes.png")
    record["visualizations"] = {"boxes": "boxes.png"}
    if not result.maps:
        return
    shape = (pixels.height, pixels.width)
    canvas, valid = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
    for item in record["objects"]:
        identifier = item["roi"]["roi_id"]
        if identifier not in result.maps:
            continue
        raw, mapped, bounds = result.maps[identifier]
        reference = f"roi-{identifier}.npz"
        np.savez_compressed(folder / reference, raw_map=raw, roi_map=mapped)
        item["anomaly"]["heatmap_reference"] = reference
        place_map(canvas, valid, bounds, mapped)
    np.savez_compressed(folder / "image-heatmap.npz", raw_map=canvas, valid_mask=valid)
    display = np.zeros(shape, dtype=np.uint8)
    values = canvas[valid].astype(np.float64)
    low, high = values.min(), values.max()
    if high > low:
        display[valid] = ((values - low) / (high - low) * 255).astype(np.uint8)
    heat = Image.merge("LA", (Image.fromarray(display), Image.fromarray(valid.astype(np.uint8) * 255)))
    heat.save(folder / "image-heatmap.png")
    record["visualizations"].update(
        image_heatmap="image-heatmap.npz", display_heatmap="image-heatmap.png", composition="max_raw_response",
        interpretation="model anomaly response; uncovered pixels indicated by valid_mask",
    )
