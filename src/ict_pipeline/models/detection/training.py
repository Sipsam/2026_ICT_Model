"""Run lifecycle for PreparedDataset detectors."""

import platform
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from time import monotonic

import torch

from ...config.settings import Credentials, ResourceSettings
from ...data.model import DataError
from ...data.prepared_dataset import PreparedDataset
from ...disk import MIB
from ...environment.monitor import _rss
from ...evaluation.contracts import MAX_DETECTIONS
from ...evaluation.development_protocol import (
    DevelopmentProtocol, legacy_resume, protocol_code, verify_resume_exposure, verify_resume_protocol,
)
from ...evaluation.metrics import IOU_THRESHOLDS
from ...pipeline.store import RunStore, timestamp
from ...workspace import Workspace, digest_json, fingerprint_path, new_run_id
from ..checkpoint import copy_verified, load_verified, publish, tensor_bytes
from ..contracts import Progress, TrainingError
from ..readiness import step6_resume_candidate
from ..registry import DetectionModel, failure_message, prepared_resume_contract, resolve_torch_device
from .config import DetectionConfig, backend_for
from .data import DATA_CONTRACT, Cohort, export_coco, select_cohort
from .prediction import Predictor, read_run, validate


@dataclass(frozen=True)
class Request:
    workspace: Workspace
    model: DetectionModel
    draft: str
    dataset_identity: str
    config: DetectionConfig
    profile_directory: Path
    resources: ResourceSettings
    stage: str
    runs: Path
    credentials: Credentials
    resume_from: Path | None = None
    stop_after_epoch: int | None = None
    protocol_identity: str | None = None


class TimeBudgetReached(Exception):
    pass


@dataclass
class Training:
    request: Request
    store: RunStore
    metadata: dict
    cohort: Cohort
    device: str
    precision: str
    end_epoch: int
    progress: Progress
    started: float
    resume: dict | None = None
    dataset_directory: Path | None = None

    def write(self) -> None:
        self.store.write_json("run.json", self.request.credentials.redact(self.metadata))

    def check_budget(self) -> None:
        resources = self.request.resources
        if resources.time_budget_seconds is not None and monotonic() - self.started >= resources.time_budget_seconds:
            raise TimeBudgetReached
        if resources.memory_budget_mib is not None:
            used = torch.cuda.max_memory_reserved(self.device) if self.device.startswith("cuda:") else _rss()
            if used is None or used > resources.memory_budget_mib * MIB:
                raise TrainingError("Detection could not stay within its memory budget. Review device, batch size and resolution.")

    def record_epoch(self, adapter, model, epoch: int, *, train_loss: float, optimizer_steps: int,
                     state: dict | None = None, validation_loss: float | None = None,
                     backend_metrics: dict | None = None, backend_train_exposure: dict | None = None) -> bool:
        if not isfinite(train_loss) or (validation_loss is not None and not isfinite(validation_loss)):
            raise TrainingError("Detection produced a non-finite loss. Review precision and learning rate.")
        if optimizer_steps < 1:
            raise TrainingError("Detection epoch completed without an optimizer step. Review the batch and accumulation settings.")
        self.check_budget()
        cfg = self.request.config
        metrics = validate(Predictor(adapter, model, self.request.model, cfg, self.device),
                           self.cohort.validation, self.check_budget)
        score = metrics[cfg.select_by]
        history, checkpoints = self.metadata["history"], self.metadata["checkpoints"]
        if len(history) != epoch - 1:
            raise TrainingError("Unexpected detection checkpoint epoch.")
        improved = not history or score > history[checkpoints["best"]["epoch"] - 1]["validation"][cfg.select_by]
        payload = {
            "model": adapter.state_model(model).state_dict(), "epoch": epoch,
            "contract": self.metadata["contract_fingerprint"], "format": self.metadata["checkpoint_format"],
            "training_state": state,
        }
        folder = self.store.directory / "checkpoints"
        previous = {entry["path"] for entry in checkpoints.values()}
        checkpoint = publish(folder, payload, tensor_bytes(payload))
        checkpoints["last"] = checkpoint
        if improved:
            checkpoints["best"] = checkpoint
        history.append({
            "epoch": epoch, "train_loss": train_loss, "optimizer_steps": optimizer_steps,
            "validation_loss": validation_loss, "validation": metrics, "backend_metrics": backend_metrics or {},
            **({"backend_train_exposure": backend_train_exposure} if backend_train_exposure is not None else {}),
        })
        self.metadata["validation_metrics"] = metrics
        self.write()
        if cfg.checkpoint_policy == "best_last":
            for path in previous - {entry["path"] for entry in checkpoints.values()}:
                Workspace(self.store.directory).path(path).unlink(missing_ok=True)
        self.progress("detection epoch", epoch, cfg.epochs)
        stale = epoch - checkpoints["best"]["epoch"]
        if cfg.early_stopping_patience is not None and stale >= cfg.early_stopping_patience:
            self.metadata["stop_reason"] = "early_stopping"
            return True
        return False


def _fit(request: Request, store: RunStore, metadata: dict, progress: Progress, started: float, *, dry_run: bool = False) -> str:
    cfg, resources = request.config, request.resources
    backend = backend_for(request.model)
    libraries = backend.versions()
    precision = "fp32" if resources.precision == "auto" else resources.precision
    device = resolve_torch_device(torch, resources.device, backend.devices, precision=precision)
    if device.startswith("cuda:"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    saved = read_run(request.resume_from) if request.resume_from else None
    if saved:
        verify_resume_protocol(saved["contract"], request.protocol_identity)
    stage = saved["contract"]["stage"] if saved else request.stage
    if stage not in ("smoke", "overfit", "pilot", "full"):
        raise TrainingError("Invalid detection training stage in the source run.")
    paths = [request.workspace.path(f"{request.draft}/{name}") for name in ("draft.json", "objects.jsonl")]
    draft_hashes = [fingerprint_path(path) for path in paths]
    dataset = PreparedDataset(request.workspace, request.draft, expected_identity=request.dataset_identity)
    protocol = DevelopmentProtocol.verify(dataset, request.protocol_identity)
    cohort = select_cohort(dataset, cfg.task, cfg.limits(stage), protocol)
    if stage == "pilot" and any(
        len({target.category_index for row in rows for target in row.targets}) != len(cfg.classes)
        for rows in (cohort.train, cohort.validation)
    ):
        raise TrainingError("Detection Pilot requires all task classes in Train and Selection.")
    if request.model == DetectionModel.YOLO:
        if precision == "fp16":
            raise TrainingError("YOLO26 fp16 uses an upstream pretrained AMP probe. Use fp32 or native BF16.")
        if saved and resources.gradient_accumulation != 1:
            raise TrainingError("YOLO26 Resume requires gradient_accumulation: 1 for a clean epoch boundary.")
    development = protocol.exposure(
        (target.source for row in cohort.train for target in row.targets),
        (target.source for row in cohort.validation for target in row.targets),
        f"{cfg.task}: images with valid boxes and without pending annotations",
    ) if protocol else None
    if saved is not None:
        verify_resume_exposure(saved["contract"], development)
    adapter = backend.load()
    model_record = {
        "id": request.model, "family": backend.family, "architecture": backend.architecture.format(scale=cfg.scale),
        "scale": cfg.scale, "backend": backend.library, "backend_version": libraries[backend.library],
        "libraries": libraries, "candidate_weight_id": backend.weight_id.format(scale=cfg.scale.lower()),
    }
    root = Path(__file__).parents[2]
    code = (*Path(__file__).parent.glob("*.py"), root / "models/registry.py", root / "data/prepared_dataset.py",
            root / "evaluation/metrics.py", root / "models/checkpoint.py", root / "data/object_dataset.py",
            root / "models/readiness.py")
    contract = {
        "model": model_record, "stage": stage, "dataset_identity": dataset.identity, "draft_fingerprints": draft_hashes,
        "cohorts": cohort.record(), "dataset_format": backend.data_format, "dataset_contract": DATA_CONTRACT,
        "source_policy": "prepared research roles; valid non-pending images; original source and group isolation",
        "task": cfg.task, "class_order": list(cfg.classes),
        "profile": cfg.model_dump(mode="json", exclude={"checkpoint"}),
        "initialization": cfg.checkpoint.model_dump(mode="json", exclude={"source"}) if cfg.checkpoint else "scratch",
        "preprocessing": adapter.preprocessing(cfg), "augmentation": "disabled",
        "validation": {"score_floor": 0.001, "match_iou": 0.5, "max_detections_per_class_image": MAX_DETECTIONS,
                       "confidence": cfg.confidence, "ap_iou_thresholds": list(IOU_THRESHOLDS)},
        "prediction_contract": "original RGB to xyxy pixels with zero-based class IDs and raw detection scores",
        "runtime": {
            "device": device, "precision": precision, "python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "torch_threads": torch.get_num_threads(), "cuda_build": torch.version.cuda,
            "matmul_precision": torch.get_float32_matmul_precision(),
        },
        "resources": resources.model_dump(exclude={"time_budget_seconds", "memory_budget_mib"}),
        "code": {path.relative_to(root).as_posix(): fingerprint_path(path) for path in code},
    }
    if development is not None:
        contract["development"] = development
        contract["code"].update(protocol_code())
    if saved is not None:
        candidate = legacy_resume(step6_resume_candidate(contract, saved["contract"]), saved["contract"])
        matched = prepared_resume_contract(candidate, saved["contract"], "models/detection/training.py", (
            "276dfdb3da998c80edb3b7788c6a81fecb4608946beec867725ba980dae9a3d3",
            "9d28dfdff27df1c59fadd6e4398d5cfc0412117d65a69f4cf6d6057a1b9b7451",
        ))
        if matched == saved["contract"] and matched != contract:
            metadata["resume_execution_code"] = contract["code"]
            contract = matched
    metadata.update(model=model_record, contract=contract, contract_fingerprint=digest_json(contract),
                    requested_resources=resources.model_dump(), selection={"metric": cfg.select_by, "ties": "earliest"},
                    eligibility={
                        "research": "internal annotation-level research", "deployment": "unverified",
                        "backend_license": backend.license, "background_annotation_complete": False,
                        "false_positive_limit": "unannotated inspection regions can count as false positives",
                    })
    end_epoch = request.stop_after_epoch or cfg.epochs
    training = Training(request, store, metadata, cohort, device, precision, end_epoch, progress, started)
    training.check_budget()
    if not dry_run:
        (store.directory / "checkpoints").mkdir()
    if saved:
        if saved["status"] not in ("completed", "interrupted") or saved["contract"] != contract:
            raise TrainingError("The source detection run is incompatible with the current training contract.")
        records, history = saved["checkpoints"], saved["history"]
        if set(records) != {"best", "last"} or records["last"]["epoch"] != len(history) or len(history) >= end_epoch:
            raise TrainingError("The source detection run has no compatible epoch with remaining training.")
        if not dry_run:
            for record in {value["path"]: value for value in records.values()}.values():
                copy_verified(request.resume_from, store.directory, record, artifact_kind="Detection")
        training.resume = load_verified(
            request.resume_from if dry_run else store.directory, records["last"], backend.checkpoint_format,
            metadata["contract_fingerprint"], artifact_kind="Detection",
        )
        if not isinstance(training.resume["training_state"], dict):
            raise TrainingError("The checkpoint does not contain detection training state.")
        metadata.update(history=history, checkpoints=records, validation_metrics=history[-1]["validation"])
    if dry_run:
        torch.manual_seed(cfg.seed)
        model = adapter.state_model(adapter._initialize(training))
        if training.resume:
            model.load_state_dict(training.resume["model"], strict=True)
        metadata["parameters"] = {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
        return "preflight_passed"
    if backend.data_format == "coco_view":
        training.dataset_directory = export_coco(
            request.workspace, cohort, dataset.identity, cfg.task, cfg.classes,
            protocol_identity=request.protocol_identity,
        )
    training.write()
    torch.manual_seed(cfg.seed)
    progress("detection epoch", len(metadata["history"]), cfg.epochs)
    adapter.train(training)
    if [fingerprint_path(path) for path in paths] != draft_hashes:
        raise TrainingError("The prepared draft metadata or manifest changed during detection training.")
    if not metadata["history"]:
        raise TrainingError("Detection training returned without a validated checkpoint.")
    if metadata.get("stop_reason") == "early_stopping":
        return "completed"
    if len(metadata["history"]) != end_epoch:
        raise TrainingError("Detection training stopped before its requested epoch boundary.")
    if end_epoch < cfg.epochs:
        metadata["stop_reason"] = "requested_epoch_boundary"
        return "interrupted"
    return "completed"


def execute(request: Request, progress: Progress) -> Path:
    cfg = request.config.resolved(request.model)
    if request.config != cfg:
        request = replace(request, config=cfg)
    if (request.stage == "resume") != (request.resume_from is not None):
        raise TrainingError("Use --stage resume together with --resume-from.")
    if request.stop_after_epoch is not None and not 1 <= request.stop_after_epoch <= cfg.epochs:
        raise TrainingError("--stop-after-epoch must be within the planned training horizon.")
    run_id = new_run_id()
    store = RunStore(request.runs, run_id, request.credentials)
    store.directory.mkdir(parents=True, exist_ok=False)
    backend = backend_for(request.model)
    metadata = {
        "schema_version": 1, "run_id": run_id, "status": "running", "started_at": timestamp(),
        "model": {"id": request.model}, "checkpoint_format": backend.checkpoint_format, "requested_stage": request.stage,
        "draft": request.draft, "dataset_identity": request.dataset_identity, "history": [], "checkpoints": {},
        "resume_from": request.resume_from.name if request.resume_from else None,
    }
    started = monotonic()
    with store.lock():
        store.write_json("run.json", request.credentials.redact(metadata))
        try:
            progress(f"detection run {store.directory}", 0, cfg.epochs)
            metadata["status"] = _fit(request, store, metadata, progress, started)
        except TimeBudgetReached:
            metadata.update(status="interrupted", stop_reason="time_budget")
        except KeyboardInterrupt:
            metadata.update(status="interrupted", stop_reason="keyboard_interrupt")
            raise
        except Exception as exc:
            message = str(exc) if isinstance(exc, (TrainingError, DataError)) else failure_message(exc, backend)
            message = request.credentials.redact_text(message)
            metadata.update(status="failed", error=message)
            raise TrainingError(message) from None
        finally:
            metadata.update(finished_at=timestamp(), elapsed_seconds=round(monotonic() - started, 3))
            store.write_json("run.json", request.credentials.redact(metadata))
    return store.directory
