"""Command-line interface for the ICT pipeline."""

import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .app.commands import app as application_app
from .config.settings import SetupError
from .config.storage import load_core_config
from .data.commands import data_app
from .data.integrity_commands import integrity_app
from .data.model import DataError
from .environment.doctor import collect_environment
from .environment.model import EnvironmentReport
from .evaluation.prepared_commands import (
    DEFAULT_OUTPUT as PREPARED_EVALUATION_OUTPUT,
    compare_prepared,
    evaluation_app,
    run_prepared,
)
from .evaluation.prepared_population import Role
from .inspection.bundle_commands import bundle_app, export_command, serve_command
from .inspection.visual_commands import inspect_command, visual_context
from .models.asset_commands import app as weights_app
from .models.contracts import Progress, TrainingError
from .models.registry import AnomalyModel, ClassificationModel, DetectionModel
from .models.roi.config import Stage
from .pipeline.model import PipelineError
from .workspace import Workspace

app = typer.Typer(
    name="ict",
    help="Image-only PCB inspection research workflows.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

app.add_typer(application_app, name="app")
app.add_typer(data_app, name="data")
app.add_typer(integrity_app, name="integrity")
app.add_typer(evaluation_app, name="evaluation")
app.add_typer(bundle_app, name="bundle")
app.add_typer(weights_app, name="weights")
app.command("export")(export_command)
app.command("serve")(serve_command)
app.command("inspect")(inspect_command)


def _training_model(value: str) -> ClassificationModel | DetectionModel | AnomalyModel:
    models = {item.value: item for family in (ClassificationModel, DetectionModel, AnomalyModel) for item in family}
    try:
        return models[value]
    except KeyError:
        raise typer.BadParameter("Select one of: " + ", ".join(models)) from None


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"ict {version('ict-pipeline')}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
    workspace: Annotated[str | None, typer.Option(help="External Workspace for V2 workflows and doctor.")] = None,
    config: Annotated[Path | None, typer.Option(help="Core YAML settings for V2 workflows and doctor.")] = None,
) -> None:
    """Register options shared by the top-level command."""
    if (workspace is not None or config is not None) and ctx.invoked_subcommand not in {
        "doctor", "data", "train", "detect", "anomaly", "evaluate", "evaluation", "compare", "inspect",
        "export", "bundle", "serve", "weights",
    }:
        typer.echo("Top-level --workspace and --config apply to V2 research commands.", err=True)
        raise typer.Exit(code=2)
    ctx.obj = (workspace, config)


def _display_value(value: str | int | bool | None) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "unknown" if value is None else str(value)


def _display_bytes(value: int | None) -> str:
    return "unknown" if value is None else f"{value / 1024**3:,.2f} GiB"


def _print_environment(report: EnvironmentReport) -> None:
    host, python, resources = report.host, report.python, report.resources
    graphics, torch = report.graphics, report.torch
    torch_info = torch.version or (torch.detail or "version unknown").replace("_", " ")
    table = Table(title="ICT environment", show_header=False)
    table.add_column(style="cyan")
    table.add_column()
    rows = [
        ("OS", host.os),
        ("OS/kernel release", _display_value(host.release)),
        ("Architecture", _display_value(host.architecture)),
        ("In WSL", _display_value(host.wsl)),
        ("In container", _display_value(host.container)),
        ("Python", f"{python.implementation} {python.version}"),
        ("Python venv", _display_value(python.venv)),
        ("CPU", _display_value(resources.cpu_model)),
        ("Logical CPUs", _display_value(resources.logical_cpus)),
        ("RAM", _display_bytes(resources.ram_bytes)),
        ("Available RAM", _display_bytes(resources.available_ram_bytes)),
        ("Free disk (working directory)", _display_bytes(resources.working_directory_free_bytes)),
        ("GPU inventory", graphics.inventory),
    ]
    for gpu in graphics.devices:
        rows.append((
            "GPU",
            f"{_display_value(gpu.vendor)} / {_display_value(gpu.model)} / {_display_bytes(gpu.vram_bytes)} VRAM",
        ))
    rows.extend([
        ("nvidia-smi probe", graphics.nvidia_smi),
        ("NVIDIA driver", _display_value(graphics.nvidia_driver)),
        ("PyTorch", f"{torch.status} ({torch_info})"),
        ("CUDA build", _display_value(torch.cuda_build)),
        ("ROCm build", _display_value(torch.rocm_build)),
    ])
    for name, backend in (("CPU", torch.cpu), ("CUDA", torch.cuda), ("ROCm", torch.rocm), ("MPS", torch.mps)):
        value = f"Availability  {backend.availability}\nTensor test   {backend.readiness}"
        if backend.device_name is not None:
            value += f"\nDevice 0   {backend.device_name}"
        if backend.total_device_bytes is not None:
            value += f"\nDevice 0 VRAM   {_display_bytes(backend.free_device_bytes)} free / {_display_bytes(backend.total_device_bytes)} total"
        if backend.shared_memory_limit_bytes is not None:
            value += f"\nShared memory recommendation   {_display_bytes(backend.shared_memory_limit_bytes)}"
        if backend.precisions_tested:
            value += "\nTested precisions   " + ", ".join(backend.precisions_tested)
        rows.append((f"PyTorch {name}", value))
    for label, value in rows:
        table.add_row(label, Text(value))
    console = Console()
    console.print(table)
    console.print("Tool discovery")
    for tool, availability in report.tools.items():
        console.print(f"  {tool}  {availability}")
    console.print("Execution modes")
    for mode, availability in report.execution_modes.items():
        console.print(f"  {mode}  {availability}")
    if report.recommendations:
        console.print("Recommendations")
        for recommendation in report.recommendations:
            console.print(f"  - {recommendation}")


@app.command(help="Check the local runtime and PyTorch device readiness.")
def doctor(
    ctx: typer.Context,
    json_output: Annotated[bool, typer.Option("--json", help="Print the versioned JSON report.")] = False,
    device: Annotated[str | None, typer.Option(help="Requested device: auto, cpu, cuda, or cuda:N.")] = None,
    precision: Annotated[str | None, typer.Option(help="Requested precision: auto, fp32, fp16, or bf16.")] = None,
) -> None:
    workspace, config_path = ctx.obj
    root = Path.cwd()
    overrides = {
        name: value for name, value in (("workspace", workspace), ("device", device), ("precision", precision))
        if value is not None
    }
    core = None
    if config_path is not None or overrides or any(f"ICT_{name}" in os.environ for name in (
        "WORKSPACE", "DEVICE", "PRECISION",
    )):
        try:
            settings = load_core_config(root, config_path=config_path, environ=os.environ, overrides=overrides)
            if settings.workspace is not None:
                try:
                    Workspace(root / settings.workspace)
                except (OSError, ValueError, RuntimeError):
                    raise SetupError("Workspace must be a valid directory path.") from None
            core = {
                "workspace_configured": settings.workspace is not None,
                "resources": settings.resources.model_dump(),
            }
        except SetupError as exc:
            typer.echo(f"Doctor configuration failed. {exc}", err=True)
            raise typer.Exit(code=2) from None
    report = collect_environment(root)
    if json_output:
        payload = report.to_dict()
        if core is not None:
            payload["core"] = core
        typer.echo(json.dumps(payload, indent=2))
    else:
        _print_environment(report)
        if core is not None:
            typer.echo("Core settings (requested): " + json.dumps(core))


@app.command(help="Train an image-only model from a pinned PreparedDataset.")
def train(
    ctx: typer.Context,
    model: Annotated[str, typer.Option(help="V2 model ID. See ict weights list for official assets.")],
    dataset: Annotated[Path, typer.Option(help="PreparedDataset under Workspace data/interim/.")],
    profile: Annotated[Path, typer.Option(help="Model training YAML profile.")],
    expected_id: Annotated[str, typer.Option(help="Expected PreparedDataset identity.")],
    runs_dir: Annotated[Path, typer.Option(help="Workspace directory for new training runs.")] = Path("runs/training"),
    resume_from: Annotated[Path | None, typer.Option(help="Continue a trusted earlier run into a new directory.")] = None,
    approve_train: Annotated[bool, typer.Option("--approve-train", help="Authorize training and checkpoint writes.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Verify PreparedDataset and backend readiness without fitting.")] = False,
    protocol_id: Annotated[str | None, typer.Option(help="Pin the shared Development Protocol.")] = None,
    stage: Annotated[Stage, typer.Option(help="Training stage.")] = "smoke",
    stop_after_epoch: Annotated[int | None, typer.Option(min=1, help="Stop at an epoch boundary.")] = None,
) -> None:
    timings: dict[str, tuple[float, float]] = {}

    def progress(stage: str, done: int, total: int) -> None:
        now = monotonic()
        started, last = (now, float("-inf")) if done == 0 else timings.get(stage, (now, float("-inf")))
        if done == total or now - last >= 1:
            elapsed = now - started
            eta = f"{elapsed * (total - done) / done:.1f}s" if done else "unknown"
            typer.echo(f"{stage}   {done}/{total}   elapsed {elapsed:.1f}s   ETA {eta}")
            timings[stage] = (started, now)

    try:
        _train_prepared(ctx, _training_model(model), dataset, runs_dir, profile, expected_id, stage,
                        resume_from, stop_after_epoch, approve_train, dry_run, progress, protocol_id)
    except (TrainingError, SetupError, PipelineError, DataError) as exc:
        typer.echo(f"Training failed. {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (OSError, ValueError, RuntimeError):
        typer.echo("Training could not access local files. Check paths, permissions, and available storage.", err=True)
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        typer.echo("Training interrupted. Use --stage resume and --resume-from with the original profile.", err=True)
        raise typer.Exit(code=130) from None


def _train_prepared(
    ctx: typer.Context, model: ClassificationModel | DetectionModel | AnomalyModel, dataset: Path, runs_dir: Path, profile: Path | None,
    expected_id: str | None, stage: Stage, resume_from: Path | None, stop_after_epoch: int | None,
    approve_train: bool, dry_run: bool, progress: Progress, protocol_id: str | None,
) -> None:
    from .data.preprocessing.common import require_separate_output
    from .models.registry import REGISTRY
    detection = isinstance(model, DetectionModel)
    anomaly = isinstance(model, AnomalyModel)
    kind = "Anomaly" if anomaly else "Detection" if detection else "Classification"
    if profile is None or expected_id is None or len(expected_id) != 64 or any(c not in "0123456789abcdef" for c in expected_id):
        raise TrainingError(f"{kind} requires --profile and a 64-character --expected-id from ict data inspect-views.")
    if (stage == "resume") != (resume_from is not None):
        raise TrainingError("Use --stage resume together with --resume-from.")
    if protocol_id is not None and (len(protocol_id) != 64 or any(c not in "0123456789abcdef" for c in protocol_id)):
        raise TrainingError("--protocol-id requires the 64-character Development Protocol identity.")
    workspace, resources, credentials = visual_context(ctx)
    for path in (str(workspace.root), str(dataset), str(runs_dir), str(profile), str(resume_from or "")):
        credentials.protect_path(path, f"{kind} path")

    def relative(path: Path) -> str:
        if path.is_absolute():
            if not path.is_relative_to(workspace.root):
                raise TrainingError(f"{kind} dataset, runs and resume paths must be inside the Workspace.")
            path = path.relative_to(workspace.root)
        return path.as_posix()

    draft = relative(dataset)
    if not draft.startswith("data/interim/"):
        raise TrainingError(f"{kind} requires a PreparedDataset draft under Workspace data/interim/.")
    inputs = workspace.path(draft)
    runs = workspace.path(relative(runs_dir), writable=True)
    require_separate_output(inputs, runs)
    require_separate_output(workspace.path("data/interim"), runs)
    source = workspace.path(relative(resume_from)) if resume_from is not None else None
    if anomaly:
        from .models.anomaly.config import read_profile

        config = read_profile(profile).resolved(model)
        if not REGISTRY[model].supports_resume and (stage == "resume" or stop_after_epoch is not None):
            raise TrainingError("PatchCore has one complete fit and no epoch stop or partial fit recovery.")
        if stage != "resume":
            config.limits(stage)
    elif detection:
        from .models.detection.config import read_profile

        config = read_profile(profile).resolved(model)
        if stage != "resume":
            config.limits(stage)
    else:
        from .models.roi.config import read_profile as read_classification_profile

        config = read_classification_profile(profile)
        if stage != "resume":
            config.train_cap(stage)
    if config.checkpoint is not None:
        for value in config.checkpoint.model_dump().values():
            if isinstance(value, str):
                credentials.protect_path(value, f"{kind} checkpoint profile")
    if stop_after_epoch is not None and (config.epochs is None or stop_after_epoch > config.epochs):
        raise TrainingError("--stop-after-epoch must be within the planned training horizon.")
    typer.echo(credentials.redact_text(json.dumps({
        "model": model, "backend_id": REGISTRY[model].architecture.format(scale=getattr(config, "scale", "")), "stage": stage,
        "draft": draft, "expected_id": expected_id, "protocol_id": protocol_id, "runs": str(runs),
        "profile": config.model_dump(mode="json"), "resources": resources.model_dump(),
    })))
    if not dry_run and not approve_train:
        raise TrainingError("Training requires explicit approval. Review the scope above, then pass --approve-train.")

    if not all(workspace.path(f"{draft}/{name}").is_file() for name in ("draft.json", "objects.jsonl")):
        raise TrainingError("PreparedDataset metadata or object manifest is missing from the pinned draft.")
    backend = REGISTRY[model]
    backend.versions()
    try:
        if anomaly:
            from .models.anomaly.training import Request, execute, _fit
        elif detection:
            from .models.detection.training import Request, execute, _fit
        else:
            from .models.roi.training import Request, execute, _fit
    except (ImportError, RuntimeError) as exc:
        from .models.registry import failure_message

        raise TrainingError(failure_message(exc, backend)) from None

    request = Request(
        workspace, model, draft, expected_id, config, profile.resolve().parent, resources,
        stage, runs, credentials, source, stop_after_epoch, protocol_id,
    )
    if dry_run:
        from .models.readiness import inspect_training

        report = inspect_training(request, _fit, backend)
        typer.echo(json.dumps(credentials.redact(report)))
        return
    run = execute(request, progress)
    metadata = json.loads((run / "run.json").read_bytes())
    typer.echo(f"{model} {metadata['status']}   run {run}")
    for role, record in metadata["checkpoints"].items():
        typer.echo(f"{role}   {run / record['path']}   SHA-256 {record['sha256']}")


@app.command(help="Predict original-image boxes from an Architecture D detection checkpoint.")
def detect(
    ctx: typer.Context,
    image: Annotated[Path, typer.Argument(help="Original source image.")],
    run: Annotated[Path, typer.Option(help="Published local Architecture D detector run.")],
    request_id: Annotated[str, typer.Option(help="Identifier to return with the predictions.")],
    checkpoint: Annotated[Literal["best", "last"], typer.Option()] = "best",
    expected_sha256: Annotated[str | None, typer.Option(help="Optional independent checkpoint SHA-256 pin.")] = None,
    score_floor: Annotated[float, typer.Option(min=0.001, max=1.0)] = 0.001,
) -> None:
    try:
        from PIL import Image

        from .models.detection.prediction import load_predictor

        workspace, resources, credentials = visual_context(ctx)
        paths = [path if path.is_absolute() else workspace.path(path.as_posix()) for path in (image, run)]
        for path in (*paths, request_id):
            credentials.protect_path(str(path), "Detection input")
        source, model_run = paths
        with redirect_stdout(sys.stderr):
            predictor = load_predictor(model_run, checkpoint=checkpoint, device=resources.device,
                                       expected_sha256=expected_sha256)
            with Image.open(source) as pixels:
                prediction = predictor.predict(pixels.convert("RGB"), request_id, score_floor=score_floor)
        typer.echo(json.dumps(asdict(prediction), allow_nan=False))
    except (TrainingError, PipelineError, SetupError) as exc:
        typer.echo(f"Detection failed. {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (ImportError, OSError, ValueError, RuntimeError):
        typer.echo("Detection failed. Check the local image, checkpoint, and backend dependencies.", err=True)
        raise typer.Exit(code=1) from None


@app.command(help="Predict a raw anomaly score and heatmap for one RGB object crop.")
def anomaly(
    ctx: typer.Context,
    image: Annotated[Path, typer.Argument(help="RGB object crop.")],
    run: Annotated[Path, typer.Option(help="Published local anomaly run.")],
    roi_id: Annotated[str, typer.Option(help="Identifier to return with the prediction.")],
    expected_sha256: Annotated[str | None, typer.Option(help="Optional independent artifact SHA-256 pin.")] = None,
) -> None:
    try:
        from PIL import Image

        from .models.anomaly.prediction import load_predictor

        workspace, resources, credentials = visual_context(ctx)
        source, model_run = [path if path.is_absolute() else workspace.path(path.as_posix()) for path in (image, run)]
        for value in (str(source), str(model_run), roi_id):
            credentials.protect_path(value, "Anomaly input")
        with redirect_stdout(sys.stderr):
            predictor = load_predictor(model_run, expected_sha256=expected_sha256, device=resources.device)
            with Image.open(source) as pixels:
                prediction = predictor.predict(pixels, roi_id)
        typer.echo(json.dumps({
            "roi_id": prediction.roi_id, "model_id": prediction.model_id, "raw_score": prediction.raw_score,
            "raw_map": prediction.raw_map.tolist(), "map_size": prediction.map_size,
            "transform": {**asdict(prediction.transform), "scale_xy": prediction.transform.scale_xy},
        }, allow_nan=False))
    except (TrainingError, PipelineError, SetupError) as exc:
        typer.echo(f"Anomaly prediction failed. {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (ImportError, OSError, ValueError, RuntimeError):
        typer.echo("Anomaly prediction failed. Check the RGB crop, checkpoint, and backend dependencies.", err=True)
        raise typer.Exit(code=1) from None


@app.command(help="Evaluate completed V2 model runs on a pinned PreparedDataset.")
def evaluate(
    ctx: typer.Context,
    runs: Annotated[list[Path], typer.Option("--run", help="One completed V2 model run directory.")],
    dataset: Annotated[Path, typer.Option(help="PreparedDataset under Workspace data/interim/.")],
    expected_id: Annotated[str, typer.Option(help="PreparedDataset SHA-256 identity.")],
    artifact_sha256: Annotated[str | None, typer.Option(help="Required SHA-256 pin for a single run checkpoint.")] = None,
    role: Annotated[Role, typer.Option(help="Development population role.")] = Role.RESEARCH,
    checkpoint: Annotated[Literal["best", "last"] | None, typer.Option(help="Default: best, or last for anomaly.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Workspace directory for new evaluation attempts.")] = PREPARED_EVALUATION_OUTPUT,
    profile: Annotated[Path | None, typer.Option(help="Evaluation profile YAML.")] = None,
    reuse: Annotated[Path | None, typer.Option(help="Completed evaluation JSON providing cached predictions.")] = None,
) -> None:
    run_prepared(ctx, runs, dataset, expected_id, role, artifact_sha256, profile, output_dir, checkpoint, reuse)


@app.command(help="Compare sealed V2 evaluation reports with matching evaluation contracts.")
def compare(
    ctx: typer.Context,
    reports: Annotated[list[Path], typer.Argument(help="Completed V2 evaluation reports.")],
    prepared: Annotated[bool, typer.Option(hidden=True)] = False,
) -> None:
    compare_prepared(ctx, reports)


@app.command(help="Preview or remove an explicitly selected managed pytest session.")
def clean(
    root: Annotated[Path | None, typer.Option(help="Parent used by pytest --ict-artifact-root.")] = None,
    older_than_hours: Annotated[float, typer.Option(min=0, help="Minimum age of an eligible session.")] = 24,
    dry_run: Annotated[bool, typer.Option(help="Preview managed sessions. This is the default.")] = False,
    delete: Annotated[str | None, typer.Option(help="Exact session ID from a preview.")] = None,
    confirm: Annotated[bool, typer.Option(help="Authorize deletion of the specified session ID.")] = False,
) -> None:
    from math import isfinite

    from .test_artifacts import artifact_root, delete_session, preview_cleanup

    if not isfinite(older_than_hours):
        raise typer.BadParameter("Provide a finite minimum age.")
    if dry_run and delete or confirm and not delete:
        raise typer.BadParameter("Use preview or specify --delete ID --confirm.")
    try:
        managed = artifact_root(root)
        candidates = list(preview_cleanup(managed, age_hours=older_than_hours))
        for item in candidates:
            size = f"{item.logical_bytes} logical bytes" if item.logical_bytes is not None else "size unavailable"
            typer.echo(f"{item.path} | {item.owner} | {item.status} | {size} | {item.detail}")
        if not candidates:
            typer.echo(f"No registered sessions under {managed}.")
        if delete:
            if not confirm:
                raise PipelineError("Review the preview and pass --delete ID --confirm to authorize that session.")
            delete_session(managed, delete, age_hours=older_than_hours)
            typer.echo(f"Removed session {delete}.")
    except (OSError, PipelineError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, PipelineError) else "Check access to the managed test artifact root."
        typer.echo(f"Cleanup failed. {detail}", err=True)
        raise typer.Exit(code=1) from None
