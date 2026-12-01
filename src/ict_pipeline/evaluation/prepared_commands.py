"""CLI entry points for independent Architecture D evaluation artifacts."""

import json
import os
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

import typer
import yaml
from pydantic import ValidationError

from ..config.settings import Credentials, ResourceSettings, SetupError
from ..config.storage import SetupFiles, load_core_config
from ..data.model import DataError
from ..inspection.contracts import VisualError
from ..models.contracts import TrainingError
from ..pipeline.model import PipelineError
from ..workspace import Workspace
from .contracts import EvaluationError
from .prepared_population import Role, Task

evaluation_app = typer.Typer(help="Inspect, calibrate and select policies for prepared evaluations.", no_args_is_help=True)
external_app = typer.Typer(help="Run the frozen Step 9 external crop diagnostic.", no_args_is_help=True)
evaluation_app.add_typer(external_app, name="external-crops")
regions_app = typer.Typer(help="Run the frozen Step 9 SolDef_AI original-image diagnostic.", no_args_is_help=True)
evaluation_app.add_typer(regions_app, name="external-regions")
DEFAULT_OUTPUT = Path("outputs/evaluation/prepared")
Artifact = Annotated[Path, typer.Argument(help="Workspace-relative or absolute path to an artifact JSON file.")]


@dataclass(frozen=True)
class Local:
    workspace: Workspace
    resources: ResourceSettings
    credentials: Credentials

    def reference(self, path: Path) -> str:
        self.credentials.protect_path(str(path), "Evaluation path")
        if path.is_absolute():
            if not path.is_relative_to(self.workspace.root):
                raise EvaluationError("Evaluation references must be inside the Workspace.")
            path = path.relative_to(self.workspace.root)
        relative = path.as_posix()
        self.workspace.path(relative)
        return relative


def local(ctx: typer.Context) -> Local:
    root = Path.cwd()
    workspace_option, config = ctx.find_root().obj
    credentials = SetupFiles.read(root, None).credentials(os.environ)
    for path in (workspace_option, config):
        if path is not None:
            credentials.protect_path(str(path), "Evaluation configuration path")
    overrides = {"workspace": workspace_option} if workspace_option is not None else {}
    core = load_core_config(root, config_path=config, environ=os.environ, overrides=overrides)
    workspace = Workspace(root / core.workspace if core.workspace else root)
    credentials.protect_path(str(workspace.root), "Evaluation Workspace")
    return Local(workspace, core.resources, credentials)


@contextmanager
def guarded(ctx: typer.Context):
    settings = None
    try:
        settings = local(ctx)
        yield settings
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, error["loc"])) for error in exc.errors(include_input=False))
        typer.echo(f"Invalid evaluation profile or requirements. Check {fields or 'cross-field constraints'}.", err=True)
        raise typer.Exit(2) from None
    except (EvaluationError, SetupError, TrainingError, PipelineError, DataError, VisualError) as exc:
        message = settings.credentials.redact_text(str(exc)) if settings else str(exc)
        typer.echo(f"Evaluation failed. {message}", err=True)
        raise typer.Exit(1) from None
    except ImportError:
        typer.echo("Evaluation needs the local model backend and numerical evaluation dependencies.", err=True)
        raise typer.Exit(1) from None
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError, RecursionError):
        typer.echo("Evaluation could not read or write its local inputs. Check paths and artifact contents.", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        typer.echo("Evaluation interrupted.", err=True)
        raise typer.Exit(130) from None


def _yaml(settings: Local, path: Path):
    settings.credentials.protect_path(str(path), "Evaluation profile path")
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def print_json(body) -> None:
    typer.echo(json.dumps(body, allow_nan=False))


@external_app.command("prepare")
def prepare_external_crops(
    ctx: typer.Context,
    archive: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    corpus: Annotated[str, typer.Option()] = "ulger",
) -> None:
    from ..data.preprocessing.console import console_progress
    from .external_crops import prepare

    with guarded(ctx) as settings, redirect_stdout(sys.stderr):
        identity = prepare(settings.workspace, settings.reference(archive), corpus, settings.reference(output),
                           console_progress("External crop audit", file=sys.stderr))
    print_json({"protocol": identity})


@external_app.command("run")
def run_external_crops(
    ctx: typer.Context,
    protocol: Artifact,
    expected_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    from ..data.preprocessing.console import console_progress
    from .external_crops import run

    with guarded(ctx) as settings, redirect_stdout(sys.stderr):
        fingerprint = run(settings.workspace, settings.reference(protocol), expected_id, settings.reference(output),
                          settings.resources, console_progress("External GPU crops", file=sys.stderr))
    print_json({"predictions_sha256": fingerprint})


@external_app.command("verify")
def verify_external_crops(
    ctx: typer.Context,
    protocol: Artifact,
    expected_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    from .external_crops import verify

    with guarded(ctx) as settings:
        fingerprint = verify(settings.workspace, settings.reference(protocol), expected_id, settings.reference(output))
    print_json({"status": "verified", "predictions_sha256": fingerprint})


@regions_app.command("prepare")
def prepare_external_regions(
    ctx: typer.Context,
    archive: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    from ..data.preprocessing.console import console_progress
    from .external_regions import prepare

    with guarded(ctx) as settings, redirect_stdout(sys.stderr):
        identity = prepare(settings.workspace, settings.reference(archive), settings.reference(output),
                           console_progress("External region audit", file=sys.stderr))
    print_json({"protocol": identity})


@regions_app.command("run")
def run_external_regions(
    ctx: typer.Context,
    protocol: Artifact,
    expected_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    from ..data.preprocessing.console import console_progress
    from .external_regions import run

    with guarded(ctx) as settings, redirect_stdout(sys.stderr):
        fingerprint = run(settings.workspace, settings.reference(protocol), expected_id, settings.reference(output),
                          settings.resources, console_progress("External GPU original images", file=sys.stderr))
    print_json({"predictions_sha256": fingerprint})


@regions_app.command("verify")
def verify_external_regions(
    ctx: typer.Context,
    protocol: Artifact,
    expected_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    from .external_regions import verify

    with guarded(ctx) as settings:
        fingerprint = verify(settings.workspace, settings.reference(protocol), expected_id, settings.reference(output))
    print_json({"status": "verified", "predictions_sha256": fingerprint})


def run_prepared(ctx: typer.Context, runs: list[Path], draft: Path, dataset_id: str | None, role: Role,
                 artifact_sha256: str | None, profile: Path | None, output_dir: Path,
                 checkpoint: Literal["best", "last"] | None, reuse: Path | None) -> None:
    from .prepared import Profile, Request, evaluate

    with guarded(ctx) as settings:
        if len(runs) != 1 or dataset_id is None or artifact_sha256 is None:
            raise EvaluationError("Prepared evaluation requires one --run, --expected-id and --artifact-sha256.")
        config = Profile.model_validate(_yaml(settings, profile)) if profile else Profile()
        started, last = monotonic(), float("-inf")

        def progress(stage: str, done: int, total: int) -> None:
            nonlocal last
            now = monotonic()
            if done in (0, total) or now - last >= 2:
                elapsed = now - started
                eta = f"{elapsed * (total - done) / done:.1f}s" if done else "unknown"
                typer.echo(f"{stage} {done}/{total}   elapsed {elapsed:.1f}s   ETA {eta}", err=True)
                last = now

        request = Request(
            settings.workspace, settings.reference(runs[0]), settings.reference(draft), dataset_id,
            artifact_sha256, role, config, settings.resources, settings.reference(output_dir), checkpoint,
            settings.reference(reuse) if reuse else None,
        )
        with redirect_stdout(sys.stderr):
            result = evaluate(request, progress)
        typer.echo(str(result))


def compare_prepared(ctx: typer.Context, reports: list[Path]) -> None:
    from .prepared import compare

    with guarded(ctx) as settings:
        print_json(compare(settings.workspace, tuple(settings.reference(path) for path in reports)))


@evaluation_app.command()
def population(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Option()],
    expected_id: Annotated[str, typer.Option()],
    task: Annotated[Task | None, typer.Option(help="Inspect one task. Defaults to all prepared tasks.")] = None,
    min_support: Annotated[int | None, typer.Option(min=1, help="Require this many objects per class or eligible anomaly cohort in each role.")] = None,
) -> None:
    """Inspect the research view and potential group partitions without model inference."""
    from .prepared import read_draft
    from .development_protocol import DevelopmentProtocol
    from .prepared_population import development_support, eligible, population as build_population

    with guarded(ctx) as settings:
        prepared = read_draft(settings.workspace, settings.reference(dataset), expected_id)
        summary = prepared.summary()
        common = {
            "dataset_identity": prepared.identity, "development_protocol": DevelopmentProtocol.build(prepared).record,
            "duplicate_evidence": {key: summary[key] for key in (
                "exact_duplicate_groups", "near_duplicate_candidates",
                "near_candidates_crossing_supplier_splits", "draft_groups_with_cross_supplier_near_candidates",
            )},
        }
        inventories = {}
        for selected in (task,) if task is not None else Task:
            rows, inventory = eligible(prepared, selected)
            inventories[selected] = {
                "task": selected, **inventory, "development_support": development_support(prepared, selected, rows, min_support),
                "partitions_before_checkpoint_selection_exclusions": {
                    role.value: build_population(rows, selected, role, set())[1] for role in Role
                },
            }
        print_json({**common, **inventories[task]} if task is not None else {**common, "tasks": inventories})


@evaluation_app.command()
def calibrate(
    ctx: typer.Context,
    evaluation: Artifact,
    method: Annotated[Literal["temperature", "logistic", "normal-quantile", "raw"], typer.Option()],
    bins: Annotated[int, typer.Option(min=2, max=100)] = 10,
    diagnostic: Annotated[Path | None, typer.Option(help="Optional compatible Selection or Policy report.")] = None,
    output_dir: Annotated[Path, typer.Option()] = DEFAULT_OUTPUT,
) -> None:
    """Fit a calibration artifact from a completed Calibration evaluation."""
    with guarded(ctx) as settings:
        from .prepared_calibration import calibrate as fit

        typer.echo(str(fit(settings.workspace, settings.reference(evaluation), method, settings.reference(output_dir),
                           bins=bins, diagnostic=settings.reference(diagnostic) if diagnostic else None)))


@evaluation_app.command()
def policy(
    ctx: typer.Context,
    evaluation: Artifact,
    requirements: Annotated[Path, typer.Option(help="YAML operating constraints and optional costs.")],
    calibration: Annotated[Path | None, typer.Option()] = None,
    output_dir: Annotated[Path, typer.Option()] = DEFAULT_OUTPUT,
) -> None:
    """Search operating thresholds on a completed Policy evaluation."""
    with guarded(ctx) as settings:
        from .prepared_policy import Requirements, select_policy

        config = Requirements.model_validate(_yaml(settings, requirements))
        path, status = select_policy(settings.workspace, settings.reference(evaluation), config,
                                     settings.reference(output_dir),
                                     settings.reference(calibration) if calibration else None)
        print_json({"artifact": str(path), "status": status})


@evaluation_app.command()
def compose(
    ctx: typer.Context,
    candidates: Annotated[Path, typer.Argument(help="Pinned historical Selection reports grouped by model family.")],
    output_dir: Annotated[Path, typer.Option(help="Workspace outputs directory for this frozen study.")],
    stage: Annotated[Literal["freeze", "collect", "amend-runtime", "select", "fit"], typer.Option()],
    detector: Annotated[str | None, typer.Option(help="Collect one detector's predictions and all its ROI models.")] = None,
    device: Annotated[str | None, typer.Option(help="FP32 inference device for this stage.")] = None,
) -> None:
    """Run a frozen detector-generated ROI development study."""
    from .composition import Candidates, Study, capture

    with guarded(ctx) as settings:
        config = Candidates.model_validate(_yaml(settings, candidates))
        study = Study.load(settings.workspace, config, settings.reference(output_dir))
        from .composition_study import finalize, select_compositions, validated_protocol

        frozen = study.freeze(create=True) if stage == "freeze" else validated_protocol(
            study, amend_runtime=stage == "amend-runtime",
        )
        resources = settings.resources
        if device is not None:
            resources = ResourceSettings.model_validate({**resources.model_dump(), "device": device})

        def progress(name, done, total):
            typer.echo(f"{name}: {done}/{total}", err=True)

        with redirect_stdout(sys.stderr):
            if stage in ("freeze", "amend-runtime"):
                result = {"protocol_fingerprint": frozen["artifact_fingerprint"],
                          "population": frozen["contract"]["population"],
                          "runtime_amendment_fingerprint": frozen.get("runtime_amendment_fingerprint")}
            elif stage == "collect":
                if detector not in config.detectors:
                    raise EvaluationError("Specify one of the frozen detector candidate names.")
                data = capture(study, detector, (Role.SELECTION,), [*config.classifiers, *config.anomalies],
                               resources, collect=True, progress=progress)
                result = data[Role.SELECTION]["cache"]
            else:
                result = (select_compositions if stage == "select" else finalize)(study, frozen, resources, progress)
        print_json(result)


@evaluation_app.command()
def inspect(ctx: typer.Context, artifact: Artifact) -> None:
    """Print a fingerprint-checked evaluation, calibration or policy document."""
    from .prepared import read_artifact

    with guarded(ctx) as settings:
        print_json(read_artifact(settings.workspace, settings.reference(artifact)))


@evaluation_app.command()
def verify(
    ctx: typer.Context,
    artifact: Artifact,
    against: Annotated[Path | None, typer.Option(help="Evaluation or visual configuration defining the score contract.")] = None,
) -> None:
    """Verify prediction rows or validate calibration and policy against an evaluation."""
    from .prepared import prediction_rows, read_artifact, source_evaluation

    with guarded(ctx) as settings:
        reference = settings.reference(artifact)
        body = read_artifact(settings.workspace, reference)
        if body.get("input_contract") == "detector_generated_roi":
            from ..inspection.visual_artifacts import verify_composition
            from ..inspection.visual_commands import read_visual_config

            if against is None:
                raise EvaluationError("Provide --against with the visual configuration pinning this ROI artifact.")
            config = read_visual_config(settings.workspace, settings.credentials, against)
            _, bindings, _ = verify_composition(settings.workspace, config)
            key = body["kind"]
            if not any(getattr(binding, key, {}).get("artifact_fingerprint") == body["artifact_fingerprint"]
                       for binding in bindings.values() if getattr(binding, key, None)):
                raise EvaluationError("The visual configuration does not pin this ROI artifact.")
            count = body["predictions"]["scored"]["count"]
        elif body["kind"] == "evaluation":
            if against is not None:
                raise EvaluationError("Use --against for calibration and policy artifacts.")
            count = len(prediction_rows(settings.workspace, body))
        else:
            from .prepared_calibration import load_calibration
            from .prepared_policy import load_policy

            if against is None:
                raise EvaluationError("Provide --against with the expected model's completed evaluation.")
            report = read_artifact(settings.workspace, settings.reference(against), "evaluation")
            count = len(prediction_rows(settings.workspace, report))
            if body["kind"] == "calibration":
                fitted = load_calibration(settings.workspace, reference, report["score_contract"])
                if report["model"]["family"] == "detection" and fitted["target"]["iou"] != report["profile"]["match_iou"]:
                    raise EvaluationError("Detection calibration uses a different matching IoU.")
            elif body["kind"] == "policy":
                calibration = body["calibration_reference"]
                fingerprint = None
                if calibration:
                    fitted = load_calibration(settings.workspace, calibration, report["score_contract"])
                    if report["model"]["family"] == "detection" and fitted["target"]["iou"] != report["profile"]["match_iou"]:
                        raise EvaluationError("Detection calibration uses a different matching IoU.")
                    prediction_rows(settings.workspace, source_evaluation(settings.workspace, fitted))
                    fingerprint = fitted["artifact_fingerprint"]
                load_policy(settings.workspace, reference, report["score_contract"], calibration_fingerprint=fingerprint)
                if (report["model"]["family"] == "detection"
                        and body["definition"]["matching"] != report["metrics"]["matching"]):
                    raise EvaluationError("Policy and evaluation detection matching settings differ.")
            else:
                raise EvaluationError("Unknown evaluation artifact kind.")
            prediction_rows(settings.workspace, source_evaluation(settings.workspace, body))
        print_json({"kind": body["kind"], "id": body.get("id", body["artifact_fingerprint"]),
                    "artifact_fingerprint": body["artifact_fingerprint"],
                    "verified_prediction_count": count})
