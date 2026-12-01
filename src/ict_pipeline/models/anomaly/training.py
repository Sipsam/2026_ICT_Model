"""Fit or train an anomaly model with the shared ICT run lifecycle."""

import platform
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from ...config.settings import Credentials, ResourceSettings, is_filesystem_path
from ...data.model import DataError
from ...data.prepared_dataset import PreparedDataset
from ...data.preprocessing.common import raw_file_sha256
from ...disk import MIB
from ...environment.monitor import _rss
from ...evaluation.development_protocol import (
    DevelopmentProtocol, legacy_resume, protocol_code, verify_resume_exposure, verify_resume_protocol,
)
from ...pipeline.store import RunStore, timestamp
from ...workspace import Workspace, digest_json, fingerprint_path, new_run_id
from ..checkpoint import copy_verified, load_verified, publish, tensor_bytes
from ..contracts import Progress, TrainingError
from ..readiness import step6_resume_candidate
from ..registry import AnomalyModel, failure_message, resolve_torch_device
from .adapter import isolated_seed, read_weights
from .config import AnomalyConfig, backend_for, encoder_id
from .data import CropDataset, select_cohorts
from .prediction import Predictor, read_run, validate


@dataclass(frozen=True)
class Request:
    workspace: Workspace
    model: AnomalyModel
    draft: str
    dataset_identity: str
    config: AnomalyConfig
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


def _asset(request: Request, source: str) -> Path:
    request.credentials.protect_path(source, "Anomaly asset")
    if not is_filesystem_path(source):
        raise TrainingError("Anomaly assets must be local filesystem paths.")
    path = Path(source)
    if path.drive and not path.is_absolute():
        raise TrainingError("Anomaly assets must use drive-independent paths.")
    path = (request.profile_directory / path).absolute()
    request.credentials.protect_path(str(path), "Resolved anomaly asset")
    return path


def _tensor_only(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _tensor_only(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(map(_tensor_only, value))
    return value


def _gradient_epochs(request, adapter, module, train, auxiliary, device, precision, saved, budget, progress):
    cfg, resources = request.config, request.resources
    accumulation = resources.gradient_accumulation
    steps_per_epoch = ceil(len(train) / accumulation)
    planned = steps_per_epoch * cfg.epochs
    optimizer, scheduler = adapter.optimizer(module, planned)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    first, step = 1, 0
    schedule = {
        "optimizer": type(optimizer).__name__, "scheduler": type(scheduler).__name__,
        "optimizer_settings": _tensor_only(optimizer.defaults),
        "scheduler_settings": {key: value for key, value in scheduler.state_dict().items()
                               if key in ("step_size", "gamma", "total_iters", "final_value")},
        "scheduler_interval": "optimizer step", "planned_optimizer_steps": planned,
        "dinomaly_warmup_schedule_steps": 100 if request.model == AnomalyModel.DINOMALY else None,
        "auxiliary_sampler": "shuffled and restarted each epoch" if auxiliary is not None else None,
    }
    if saved:
        state = saved["training_state"]
        first, step = saved["epoch"] + 1, state["step"]
        if step != (first - 1) * steps_per_epoch:
            raise TrainingError("Anomaly checkpoint optimizer step does not match the epoch boundary.")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
    elif auxiliary is not None:
        adapter.prepare(module, train, budget)

    end = request.stop_after_epoch or cfg.epochs
    if first > end:
        raise TrainingError("No remaining anomaly epochs after the verified checkpoint.")
    for epoch in range(first, end + 1):
        totals = {}
        auxiliary_members = set()
        auxiliary_draws = 0
        module.train()
        optimizer.zero_grad(set_to_none=True)
        stage = f"anomaly Train epoch {epoch}"
        progress(stage, 0, len(train))
        # Epoch-derived seeds make a supported epoch-boundary restart independent
        # of checkpoint serialization, validation, and auxiliary iterator history.
        with isolated_seed((cfg.seed + epoch) % 2**32, device):
            aux_iterator = iter(auxiliary) if auxiliary is not None else None
            for index, batch in enumerate(train):
                budget()
                aux_images = None
                if aux_iterator is not None:
                    item = next(aux_iterator, None)
                    if item is None:
                        aux_iterator = iter(auxiliary)
                        item = next(aux_iterator)
                    aux_images = item[0].to(device)
                    auxiliary_members.update(item[2].tolist())
                    auxiliary_draws += len(aux_images)
                images = batch["image"].to(device)
                group_capacity = accumulation * resources.batch_size
                group_size = min(group_capacity, len(train.dataset) - index // accumulation * group_capacity)
                with torch.autocast(torch.device(device).type, dtype=autocast_dtype, enabled=precision != "fp32"):
                    loss, components = adapter.loss(module, images, step, aux_images)
                if not all(torch.isfinite(value) for value in (loss, *components.values())):
                    raise TrainingError("Anomaly training produced a non-finite loss.")
                scaler.scale(loss * (len(images) / group_size)).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(train):
                    if adapter.gradient_clip is not None or precision != "fp16":
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(module.parameters(), adapter.gradient_clip or float("inf"),
                                                       error_if_nonfinite=True)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < previous_scale:
                        raise TrainingError("Anomaly AMP overflow skipped an optimizer step. Review precision.")
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    step += 1
                for key, value in {"loss": loss, **components}.items():
                    totals[key] = totals.get(key, 0) + value.detach().item() * len(images)
                progress(stage, index + 1, len(train))
        state = _tensor_only({
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step,
            "scheduler": scheduler.state_dict(),
        })
        effective = {"loss": {key: value / len(train.dataset) for key, value in totals.items()},
                     "optimizer_steps": steps_per_epoch, "schedule": schedule}
        if auxiliary is not None:
            effective["auxiliary_exposure"] = {
                "draws": auxiliary_draws, "unique_images": len(auxiliary_members),
                "membership_fingerprint": digest_json(sorted(auxiliary_members)),
            }
        yield epoch, state, effective


def _fit(request, store, metadata, progress, started, *, dry_run=False):
    cfg, resources = request.config, request.resources
    backend = backend_for(request.model)
    libraries = backend.versions()
    precision = "fp32" if resources.precision == "auto" else resources.precision
    is_patchcore = request.model == AnomalyModel.PATCHCORE
    is_efficientad = request.model == AnomalyModel.EFFICIENTAD
    if is_patchcore and (precision != "fp32" or resources.gradient_accumulation != 1):
        raise TrainingError("PatchCore requires FP32 and gradient_accumulation: 1.")
    if is_efficientad and resources.batch_size != 1:
        raise TrainingError("EfficientAD requires batch_size: 1.")
    device = resolve_torch_device(torch, resources.device, backend.devices, precision=precision)
    resume = read_run(request.resume_from, for_resume=True) if request.resume_from else None
    if resume:
        verify_resume_protocol(resume["contract"], request.protocol_identity)
    stage = resume["contract"]["stage"] if resume else request.stage
    limits = cfg.limits(stage)
    if not cfg.checkpoint and (is_efficientad or stage != "smoke"):
        raise TrainingError("Use a pinned local encoder or teacher checkpoint. Random encoders are limited to Smoke.")
    if is_efficientad and cfg.auxiliary is None:
        raise TrainingError("EfficientAD requires a pinned local ImageFolder for the official auxiliary loss.")
    paths = [request.workspace.path(f"{request.draft}/{filename}") for filename in ("objects.jsonl", "draft.json")]
    draft_hashes = [fingerprint_path(path) for path in paths]
    dataset = PreparedDataset(request.workspace, request.draft, expected_identity=request.dataset_identity)
    protocol = DevelopmentProtocol.verify(dataset, request.protocol_identity)
    train, val, cohorts = select_cohorts(dataset, cfg.normal_cohort, limits, protocol)
    if stage == "pilot" and {row.source.object_state for row in val} != {"normal", "defect"}:
        raise TrainingError("Anomaly Pilot requires eligible normal and defect objects in Selection.")
    development = protocol.exposure(
        (row.source for row in train), (row.source for row in val), f"{cfg.normal_cohort} with conflicting normal crops excluded",
    ) if protocol else None
    if resume:
        verify_resume_exposure(resume["contract"], development)
    encoder = encoder_id(request.model, cfg)
    weight_path, aux_path = None, None
    if cfg.checkpoint:
        expected_version = libraries["anomalib" if is_efficientad else "timm"]
        if cfg.checkpoint.architecture != encoder or cfg.checkpoint.library_version != expected_version:
            raise TrainingError("Anomaly initialization architecture or version does not match the selected backend.")
        weight_path = _asset(request, cfg.checkpoint.source)
    if cfg.auxiliary:
        aux_path = _asset(request, cfg.auxiliary.source)
        resolved = aux_path.resolve()
        for directory in ("data/raw", "data/extracted", "data/interim"):
            prepared = request.workspace.root / directory
            if resolved.is_relative_to(prepared) or prepared.is_relative_to(resolved):
                raise TrainingError("Stage EfficientAD auxiliary data separately from raw, extracted and prepared inputs.")
        if not aux_path.is_dir() or fingerprint_path(aux_path) != cfg.auxiliary.sha256:
            raise TrainingError("EfficientAD auxiliary ImageFolder fingerprint mismatch.")
    if device.startswith("cuda:"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    def budget(projected_bytes: int = 0):
        if resources.time_budget_seconds is not None and monotonic() - started >= resources.time_budget_seconds:
            raise TimeBudgetReached
        if projected_bytes and device.startswith("cuda:"):
            free, _ = torch.cuda.mem_get_info(device)
            allocator_cache = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if projected_bytes > free + allocator_cache:
                raise TrainingError("Projected PatchCore embeddings exceed available GPU memory. Reduce image_size or use capped Pilot.")
        if resources.memory_budget_mib is not None:
            if device.startswith("cuda:"):
                used = max(torch.cuda.max_memory_reserved(device), torch.cuda.memory_allocated(device) + projected_bytes)
            else:
                rss = _rss()
                used = None if rss is None else rss + projected_bytes
            if used is None or used > resources.memory_budget_mib * MIB:
                raise TrainingError("Anomaly execution exceeded its memory budget. Review device, batch size and resolution.")

    with isolated_seed(cfg.seed, device):
        adapter = backend.load()
        prep = adapter.preprocessing(cfg)
        model_record = {
            "id": request.model, "family": backend.family, "architecture": backend.architecture, "scale": cfg.scale,
            "encoder": encoder, "backend": backend.library, "backend_version": libraries[backend.library],
            "libraries": libraries, "fit_contract": backend.fit_contract, "artifact_contract": backend.checkpoint_format,
            "prediction_contract": "raw object score and ROI map", "scope": "global ROI",
        }
        root = Path(__file__).parents[2]
        files = (*Path(__file__).parent.glob("*.py"), root / "models/checkpoint.py", root / "models/registry.py",
                 root / "data/prepared_dataset.py", root / "data/object_dataset.py", root / "models/roi/data.py",
                 root / "models/weights.py", root / "models/readiness.py",
        )
        contract = {
            "model": model_record, "stage": stage, "dataset_identity": dataset.identity, "cohorts": cohorts,
            "draft_fingerprints": draft_hashes, "profile": cfg.model_dump(mode="json", exclude={"checkpoint", "auxiliary"}),
            "normal_cohort": cfg.normal_cohort, "preprocessing": prep.record(), "model_settings": adapter.settings(cfg),
            "initialization": cfg.checkpoint.model_dump(mode="json", exclude={"source"}) if cfg.checkpoint else "random smoke",
            "auxiliary": cfg.auxiliary.model_dump(mode="json", exclude={"source"}) if cfg.auxiliary else None,
            "validation": {"score": "raw", "threshold": None, "classifier_exposure": "unverified",
                           "detector_exposure": "unverified", "metrics": ["AUROC", "average precision"]},
            "runtime": {"device": device, "precision": precision, "python": platform.python_version(),
                        "system": platform.system(), "threads": torch.get_num_threads(), "cuda_build": torch.version.cuda,
                        "matmul_precision": torch.get_float32_matmul_precision()},
            "resources": resources.model_dump(exclude={"memory_budget_mib", "time_budget_seconds"}),
            "code": {path.relative_to(root).as_posix(): fingerprint_path(path) for path in files},
        }
        if development is not None:
            contract["development"] = development
            contract["code"].update(protocol_code())
        if resume:
            candidate = legacy_resume(step6_resume_candidate(contract, resume["contract"]), resume["contract"])
            if candidate == resume["contract"] and candidate != contract:
                metadata["resume_execution_code"] = contract["code"]
                contract = candidate
        metadata.update(model=model_record, contract=contract, contract_fingerprint=digest_json(contract),
                        eligibility={"research": "functional smoke" if stage == "smoke" else "annotation-level internal research",
                                     "deployment": "unverified",
                                     "normal_defect_coverage_verified": False, "backend_license": backend.license})
        store.write_json("run.json", request.credentials.redact(metadata))
        budget()
        saved = None
        if resume:
            if resume["contract"] != contract:
                raise TrainingError("The source run is incompatible with the anomaly training contract.")
            saved = load_verified(request.resume_from, resume["checkpoints"]["last"], backend.checkpoint_format,
                                  metadata["contract_fingerprint"], artifact_kind="Anomaly")
            if (not isinstance(saved.get("training_state"), dict)
                    or [row["epoch"] for row in resume["history"]] != list(range(1, saved["epoch"] + 1))):
                raise TrainingError("Anomaly checkpoint lacks a valid training state.")
            if saved["epoch"] >= (request.stop_after_epoch or cfg.epochs):
                raise TrainingError("No remaining anomaly epochs after the verified checkpoint.")
        weights = read_weights(weight_path, cfg.checkpoint, store.directory) if weight_path and not saved else None
        module = adapter.build(cfg, encoder, weights=weights, saved=saved["model"] if saved else None).to(device)
        if weights is not None:
            metadata["weight_transfer"] = {
                "validated_source_tensors": len(weights), "target": "teacher" if is_efficientad else "encoder",
            }
        del weights
        metadata["parameters"] = {
            "total": sum(p.numel() for p in module.parameters()),
            "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
        }
        options = {"batch_size": resources.batch_size, "num_workers": resources.workers}
        train_loader = DataLoader(CropDataset(train, dataset.identity, prep), shuffle=not is_patchcore, **options)
        val_loader = DataLoader(CropDataset(val, dataset.identity, prep), **options)
        auxiliary = adapter.auxiliary_loader(aux_path, cfg) if aux_path else None
        if auxiliary is not None:
            files = [Path(path) for path, _ in auxiliary.dataset.samples]
            hashes = [raw_file_sha256(path) for path in files]
            if protocol and not set(hashes).isdisjoint(dataset.pixel_fingerprints()):
                raise TrainingError("EfficientAD auxiliary data contains exact PreparedDataset image or crop bytes.")
            metadata["auxiliary_exposure"] = {
                "source_fingerprint": cfg.auxiliary.sha256, "provenance": cfg.auxiliary.provenance,
                "eligible_images": len(files), "indexed_population_fingerprint": digest_json(hashes),
                "source_independence": "declared provenance with production and near-duplicate independence unverified",
            }
        if dry_run:
            return "preflight_passed"
        checkpoint_dir = store.directory / "checkpoints"
        checkpoint_dir.mkdir()
        if saved:
            prior = resume["checkpoints"]["last"]
            copy_verified(request.resume_from, store.directory, prior, artifact_kind="Anomaly")
            metadata.update(checkpoints={"last": prior}, history=resume["history"].copy(),
                            validation_metrics=resume["history"][-1]["validation"])
            store.write_json("run.json", request.credentials.redact(metadata))

        def phases():
            if is_patchcore:
                yield 1, None, adapter.fit(
                    module, train_loader, device, budget, progress, shard_batches=cfg.coreset_shard_batches,
                )
            else:
                yield from _gradient_epochs(request, adapter, module, train_loader, auxiliary, device, precision,
                                            saved, budget, progress)

        total = cfg.epochs or 1
        progress("anomaly fit" if is_patchcore else "anomaly epoch", len(metadata["history"]), total)
        for epoch, training_state, effective in phases():
            metrics = validate(Predictor(request.model, adapter, module, prep, device), val_loader, budget)
            if [fingerprint_path(path) for path in paths] != draft_hashes:
                raise TrainingError("PreparedDataset manifests changed during anomaly execution.")
            if aux_path is not None and fingerprint_path(aux_path) != cfg.auxiliary.sha256:
                raise TrainingError("EfficientAD auxiliary data changed during training.")
            budget()
            payload = {"format": backend.checkpoint_format, "contract": metadata["contract_fingerprint"], "epoch": epoch,
                       "model": module.model.state_dict(), "training_state": training_state}
            record = publish(checkpoint_dir, payload, tensor_bytes(payload) + MIB)
            previous = metadata["checkpoints"].get("last")
            metadata["checkpoints"]["last"] = record
            metadata["history"].append({"epoch": epoch, "effective": effective, "validation": metrics})
            metadata["validation_metrics"] = metrics
            store.write_json("run.json", request.credentials.redact(metadata))
            if previous:
                Workspace(store.directory).path(previous["path"]).unlink(missing_ok=True)
            progress("anomaly fit" if is_patchcore else "anomaly epoch", epoch, total)
    if request.stop_after_epoch is not None and request.stop_after_epoch < total:
        metadata["stop_reason"] = "requested_epoch_boundary"
        return "interrupted"
    return "completed"


def execute(request: Request, progress: Progress) -> Path:
    cfg = request.config.resolved(request.model)
    request = replace(request, config=cfg)
    backend = backend_for(request.model)
    if (request.stage == "resume") != (request.resume_from is not None):
        raise TrainingError("Use --stage resume together with --resume-from.")
    if not backend.supports_resume and (request.resume_from or request.stop_after_epoch is not None):
        raise TrainingError("PatchCore publishes a complete memory bank and has no partial fit recovery.")
    if request.stop_after_epoch is not None and not 1 <= request.stop_after_epoch <= cfg.epochs:
        raise TrainingError("Stop epoch must be within the planned training horizon.")
    run_id = new_run_id()
    store = RunStore(request.runs, run_id, request.credentials)
    store.directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1, "run_id": run_id, "status": "running", "started_at": timestamp(),
        "model": {"id": request.model}, "checkpoint_format": backend.checkpoint_format,
        "draft": request.draft, "dataset_identity": request.dataset_identity, "history": [], "checkpoints": {},
        "requested_stage": request.stage, "requested_resources": request.resources.model_dump(),
        "resume_from": request.resume_from.name if request.resume_from else None,
    }
    started = monotonic()
    with store.lock():
        store.write_json("run.json", request.credentials.redact(metadata))
        try:
            progress(f"anomaly run {store.directory}", 0, cfg.epochs or 1)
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
