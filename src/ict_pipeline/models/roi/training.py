"""Execute classification runs and continue verified epoch-boundary checkpoints."""

import platform
from dataclasses import dataclass
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from random import Random
from time import monotonic

import torch

from ...config.settings import Credentials, ResourceSettings
from ...data.model import DataError
from ...data.prepared_dataset import CLASSIFICATION_CLASSES, PreparedDataset
from ...evaluation.development_protocol import (
    DevelopmentProtocol, legacy_resume, protocol_code, verify_resume_exposure, verify_resume_protocol,
)
from ...disk import MIB
from ...environment.monitor import _rss
from ...pipeline.store import RunStore, timestamp
from ...workspace import Workspace, digest_json, fingerprint_path, new_run_id
from ..checkpoint import tensor_bytes
from ..contracts import Progress, TrainingError
from ..readiness import step6_resume_candidate
from ..registry import ClassificationModel, failure_message, prepared_resume_contract, resolve_torch_device
from .adapter import resolve_initialization
from .checkpoint import backend_for, copy_verified, load_verified, model_record, publish, read_run
from .config import ClassificationConfig, Stage
from .data import CropDataset, load_views
from .loop import class_weights, loader, make_optimizer, make_scheduler, train_epoch, validate_epoch


@dataclass(frozen=True)
class Request:
    workspace: Workspace
    model: ClassificationModel
    draft: str
    dataset_identity: str
    config: ClassificationConfig
    profile_directory: Path
    resources: ResourceSettings
    stage: Stage
    runs: Path
    credentials: Credentials
    resume_from: Path | None = None
    stop_after_epoch: int | None = None
    protocol_identity: str | None = None


class _TimeBudgetReached(Exception):
    pass


def _check_budget(resources: ResourceSettings, device: str, started: float) -> None:
    if resources.time_budget_seconds is not None and monotonic() - started >= resources.time_budget_seconds:
        raise _TimeBudgetReached
    if resources.memory_budget_mib is not None:
        measured = torch.cuda.max_memory_reserved(device) if device.startswith("cuda:") else _rss()
        if measured is None:
            raise TrainingError("This runtime cannot monitor a process memory budget. Leave memory_budget_mib unset.")
        if measured > resources.memory_budget_mib * MIB:
            raise TrainingError("Classification exceeded its memory budget. Reduce batch_size or image_size for a new run.")


def _code_record() -> dict[str, str]:
    root = Path(__file__).parents[2]
    files = (
        *Path(__file__).parent.glob("*.py"), root / "models/registry.py", root / "models/checkpoint.py",
        root / "models/readiness.py",
        root / "data/prepared_dataset.py", root / "data/object_dataset.py",
    )
    return {path.relative_to(root).as_posix(): fingerprint_path(path) for path in files}


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _restore_optimizer(optimizer: torch.optim.Optimizer, state: dict, next_lrs: list[float]) -> None:
    current = optimizer.state_dict()
    saved_groups = state["param_groups"]
    if len(saved_groups) != len(current["param_groups"]) or [group["lr"] for group in saved_groups] != next_lrs:
        raise ValueError
    for saved, expected in zip(saved_groups, current["param_groups"], strict=True):
        if {key: value for key, value in saved.items() if key != "lr"} != {
            key: value for key, value in expected.items() if key != "lr"
        }:
            raise ValueError
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        expected_ids = {index for group in saved_groups for index in group["params"]}
        if state["state"].keys() != expected_ids:
            raise ValueError
        for saved_group, live_group in zip(saved_groups, optimizer.param_groups, strict=True):
            for index, parameter in zip(saved_group["params"], live_group["params"], strict=True):
                entry = state["state"][index]
                if not all(
                    isinstance(entry[key], torch.Tensor) and entry[key].shape == shape
                    for key, shape in (("step", ()), ("exp_avg", parameter.shape), ("exp_avg_sq", parameter.shape))
                ):
                    raise ValueError
    optimizer.load_state_dict(state)


def _resume(
    source: Path, destination: Path, metadata: dict, saved: dict, model: torch.nn.Module,
    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LambdaLR, scaler: torch.amp.GradScaler,
    device: str, end_epoch: int,
) -> tuple[int, float, int]:
    if (
        saved.get("status") not in ("running", "interrupted", "failed")
        or saved.get("contract") != metadata["contract"]
        or saved.get("contract_fingerprint") != metadata["contract_fingerprint"]
    ):
        raise TrainingError("Resume requires an unfinished run with the same dataset, model, profile, code and runtime.")
    records = saved.get("checkpoints")
    if not isinstance(records, dict) or records.keys() != {"best", "last"}:
        raise TrainingError("Resume requires valid best and last checkpoint records.")
    try:
        history = saved["history"]
        epoch = records["last"]["epoch"]
        best_epoch = records["best"]["epoch"]
        if epoch >= end_epoch:
            raise TrainingError("The source epoch must precede the requested stopping epoch.")
        if (
            not 1 <= best_epoch <= epoch
            or (best_epoch == epoch and records["best"] != records["last"])
            or [entry["epoch"] for entry in history] != list(range(1, epoch + 1))
        ):
            raise ValueError
        payload = load_verified(source, records["last"], metadata["checkpoint_format"], metadata["contract_fingerprint"])
        best, stale = payload["best"], payload["stale"]
        metric = metadata["contract"]["profile"]["select_by"]
        if (
            type(stale) is not int or stale != epoch - best_epoch or not isfinite(best)
            or best != history[best_epoch - 1]["validation"][metric]
            or payload["scheduler"]["last_epoch"] != epoch
            or bool(payload["scaler"]) != scaler.is_enabled()
            or (payload["cuda_rng"] is not None) != device.startswith("cuda:")
        ):
            raise ValueError
        model.load_state_dict(payload["model"], strict=True)
        _restore_optimizer(optimizer, payload["optimizer"], payload["scheduler"]["_last_lr"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        for key in ("best", "last") if best_epoch != epoch else ("last",):
            copy_verified(source, destination, records[key])
        torch.set_rng_state(payload["rng"])
        if payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], device)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError):
        raise TrainingError("Resume requires compatible optimizer, scheduler, epoch, scaler and RNG state.") from None
    metadata.update(history=history, checkpoints=records, validation_metrics=history[-1]["validation"])
    return epoch + 1, best, stale


def _fit(request: Request, store: RunStore, metadata: dict, progress: Progress, started: float, *, dry_run: bool = False) -> str:
    backend = backend_for(request.model)
    config, resources = request.config, request.resources
    libraries = backend.versions()
    precision = "fp32" if resources.precision == "auto" else resources.precision
    device = resolve_torch_device(torch, resources.device, backend.devices, precision=precision)
    if device.startswith("cuda:"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    _check_budget(resources, device, started)
    draft_root = Workspace(request.workspace.path(request.draft))
    manifest_paths = [draft_root.path(name) for name in ("draft.json", "objects.jsonl")]
    manifest_before = [fingerprint_path(path) for path in manifest_paths]
    dataset = PreparedDataset(request.workspace, request.draft, expected_identity=request.dataset_identity)
    protocol = DevelopmentProtocol.verify(dataset, request.protocol_identity)
    train_rows, val_rows = load_views(dataset)
    if protocol:
        val_rows = tuple(row for row in val_rows if protocol.selects(row.source))
    saved = read_run(request.resume_from) if request.resume_from else None
    if saved is not None:
        verify_resume_protocol(saved["contract"], request.protocol_identity)
    if saved is not None and not saved.get("checkpoints"):
        raise TrainingError("The source run has no published classification checkpoint.")
    stage = saved.get("contract", {}).get("stage") if saved is not None else request.stage
    if stage not in ("smoke", "overfit", "pilot", "full"):
        raise TrainingError("Invalid classification stage in the source run.")
    cap = config.train_cap(stage)
    if cap is not None and cap < len(train_rows):
        indices = sorted(Random(config.seed).sample(range(len(train_rows)), cap))
        train_rows = tuple(train_rows[index] for index in indices)
    if not val_rows:
        raise TrainingError("Classification requires a non-empty Selection role.")
    if stage == "pilot" and any(
        len({row.class_index for row in rows}) != len(CLASSIFICATION_CLASSES) for rows in (train_rows, val_rows)
    ):
        raise TrainingError("Classification Pilot requires all six classes in Train and Selection.")
    development = protocol.exposure(
        (row.source for row in train_rows), (row.source for row in val_rows), "classification target RGB crops",
    ) if protocol else None
    if saved is not None:
        verify_resume_exposure(saved["contract"], development)
    torch.manual_seed(config.seed)
    adapter = backend.load()
    weights = resolve_initialization(
        backend, config.checkpoint, request.profile_directory, libraries, request.credentials,
    ) if config.checkpoint else None
    classifier, preprocess = adapter.build(backend, config, weights=weights if saved is None else None, output=store.directory)
    model = classifier.model.to(device)
    train = CropDataset(train_rows, dataset.identity, "train", preprocess, config.horizontal_flip)
    val = CropDataset(val_rows, dataset.identity, "validation", preprocess)
    if (request.model == ClassificationModel.EFFICIENTNET and config.strategy == "full"
            and config.image_size == 32 and (resources.batch_size == 1 or len(train) % resources.batch_size == 1)):
        raise TrainingError("EfficientNetV2-S full tuning at 32 pixels needs at least two samples in every batch. Increase image_size.")
    parameters = classifier.parameter_counts()
    if classifier.source_tensor_count is not None:
        metadata["weight_transfer"] = {
            "validated_source_tensors": classifier.source_tensor_count, "target": "encoder",
            "new_head_outputs": len(CLASSIFICATION_CLASSES),
        }
    weight = class_weights(train_rows, device) if config.class_weight == "inverse_frequency" else None
    optimizer = make_optimizer(classifier, config)
    scheduler = make_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    runtime = {
        "device": device, "precision": precision, "libraries": libraries, "python": platform.python_version(),
        "system": platform.system(), "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
        "cuda_build": torch.version.cuda, "cuda_name": torch.cuda.get_device_name(device) if device.startswith("cuda:") else None,
    }
    initialization = config.checkpoint.model_dump(mode="json", exclude={"source"}) if config.checkpoint else None
    if initialization is not None and config.checkpoint.format == "safetensors":
        initialization["decoder_version"] = version("safetensors")
    cohorts = {
        role: {"objects": len(rows), "fingerprint": digest_json([row.source.object_id for row in rows])}
        for role, rows in (("train", train_rows), ("validation", val_rows))
    }
    contract = {
        "model": model_record(request.model, backend, libraries), "stage": stage,
        "dataset_identity": dataset.identity, "cohorts": cohorts, "class_order": list(CLASSIFICATION_CLASSES),
        "preprocessing": preprocess.record(), "profile": config.model_dump(mode="json", exclude={"checkpoint"}),
        "initialization": initialization, "runtime": runtime, "code": _code_record(),
        "resources": resources.model_dump(exclude={"time_budget_seconds", "memory_budget_mib"}),
    }
    if development is not None:
        contract["development"] = development
        contract["code"].update(protocol_code())
    if saved is not None:
        candidate = legacy_resume(step6_resume_candidate(contract, saved["contract"]), saved["contract"])
        matched = prepared_resume_contract(candidate, saved["contract"], "models/roi/training.py", (
            "a4ccc92f395440c1e2e6fa040b07219a1a509741024b3ae50bcb3fae1913e761",
            "293c3e2a3103c557d0c1aa9bfd3176c9d31b871b49756613b7bb45dc3a06783e",
        ))
        if matched == saved["contract"] and matched != contract:
            metadata["resume_execution_code"] = contract["code"]
            contract = matched
    metadata.update(
        contract=contract, contract_fingerprint=digest_json(contract),
        parameters=parameters, requested_resources=resources.model_dump(),
        train_class_weights=weight.tolist() if weight is not None else None,
        eligibility={
            "backend_license": backend.license, "candidate_weight_license": backend.weight_license,
            "candidate_weight_deployment": backend.weight_deployment,
            "applied_weight_license": weights.spec.license if weights else None,
            "research": "internal annotation-level research", "deployment": "unverified",
        },
    )
    folder = store.directory / "checkpoints"
    folder.mkdir()
    end_epoch = request.stop_after_epoch or config.epochs
    start_epoch, best, stale = 1, None, 0
    if saved is not None:
        start_epoch, best, stale = _resume(
            request.resume_from, store.directory, metadata, saved, model, optimizer, scheduler, scaler, device, end_epoch,
        )
    if dry_run:
        metadata["class_support"] = {
            role: {name: sum(row.class_index == index for row in rows)
                   for index, name in enumerate(CLASSIFICATION_CLASSES)}
            for role, rows in (("train", train_rows), ("validation", val_rows))
        }
        return "preflight_passed"
    _write_run(store, request, metadata)
    val_batches = loader(val, resources, config.seed, train=False)
    def check_budget() -> None:
        _check_budget(resources, device, started)

    for epoch in range(start_epoch, end_epoch + 1):
        progress("classification epochs", epoch - 1, config.epochs)
        lrs = scheduler.get_last_lr()
        train_loss, steps = train_epoch(
            classifier, loader(train, resources, config.seed + epoch, train=True), optimizer, scaler, weight, device,
            precision, resources.gradient_accumulation, progress, check_budget,
        )
        validation = validate_epoch(model, val_batches, device, precision, progress, check_budget)
        check_budget()
        scheduler.step()
        score = validation[config.select_by]
        if score is None:
            raise TrainingError("The checkpoint selection metric is undefined for this Validation cohort.")
        improved = best is None or (score < best if config.select_by == "loss" else score > best)
        if improved:
            best, stale = score, 0
        else:
            stale += 1
        payload = {
            "format": backend.checkpoint_format, "contract": metadata["contract_fingerprint"], "epoch": epoch,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "best": best, "stale": stale,
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.startswith("cuda:") else None,
        }
        record = publish(folder, _cpu_tree(payload), tensor_bytes(payload) + MIB)
        previous = metadata["checkpoints"]
        metadata["checkpoints"] = {"best": record if improved else previous["best"], "last": record}
        metadata["validation_metrics"] = validation
        metadata["history"].append({
            "epoch": epoch, "train_loss": train_loss, "optimizer_steps": steps, "learning_rates": lrs,
            "validation": validation,
        })
        _write_run(store, request, metadata)
        if config.checkpoint_policy == "best_last":
            keep = {entry["path"] for entry in metadata["checkpoints"].values()}
            for path in {entry["path"] for entry in previous.values()} - keep:
                Workspace(store.directory).path(path).unlink(missing_ok=True)
        progress("classification epochs", epoch, config.epochs)
        if config.early_stopping_patience is not None and stale >= config.early_stopping_patience:
            metadata["stop_reason"] = "early_stopping"
            break
    if manifest_before != [fingerprint_path(path) for path in manifest_paths]:
        raise TrainingError("The prepared draft metadata or manifest changed during classification training.")
    for entry in {value["path"]: value for value in metadata["checkpoints"].values()}.values():
        load_verified(store.directory, entry, backend.checkpoint_format, metadata["contract_fingerprint"])
    if end_epoch < config.epochs and metadata.get("stop_reason") != "early_stopping":
        metadata["stop_reason"] = "requested_epoch_boundary"
        return "interrupted"
    return "completed"


def _write_run(store: RunStore, request: Request, metadata: dict) -> None:
    store.write_json("run.json", request.credentials.redact(metadata))


def execute(request: Request, progress: Progress) -> Path:
    backend = backend_for(request.model)
    run_id = new_run_id()
    store = RunStore(request.runs, run_id, request.credentials)
    store.directory.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    metadata = {
        "schema_version": 1, "run_id": run_id, "status": "running", "started_at": timestamp(),
        "model": {"id": str(request.model), "architecture": backend.architecture},
        "checkpoint_format": backend.checkpoint_format, "requested_stage": request.stage,
        "draft": request.draft, "dataset_identity": request.dataset_identity, "history": [], "checkpoints": {},
        "resume_from": request.resume_from.name if request.resume_from else None,
    }
    with store.lock():
        _write_run(store, request, metadata)
        try:
            progress(f"classification run {store.directory}", 0, request.config.epochs)
            metadata["status"] = _fit(request, store, metadata, progress, started)
        except _TimeBudgetReached:
            metadata.update(status="interrupted", stop_reason="time_budget")
        except KeyboardInterrupt:
            metadata.update(status="interrupted", stop_reason="keyboard_interrupt")
            raise
        except Exception as exc:
            message = str(exc) if isinstance(exc, (TrainingError, DataError)) else failure_message(exc, backend)
            metadata.update(status="failed", error=request.credentials.redact_text(message))
            raise TrainingError(request.credentials.redact_text(message)) from None
        finally:
            metadata.update(finished_at=timestamp(), elapsed_seconds=round(monotonic() - started, 3))
            _write_run(store, request, metadata)
    return store.directory
