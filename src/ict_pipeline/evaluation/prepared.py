"""Run and publish independent PreparedDataset evaluation attempts."""

import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.metadata import version
from math import exp, isclose, isfinite
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config.settings import ResourceSettings
from ..data.prepared_dataset import PreparedDataset
from ..disk import MIB
from ..models.contracts import Progress
from ..models.registry import AnomalyModel, ClassificationModel, DetectionModel, REGISTRY, resolve_torch_device
from ..pipeline.store import RunStore, timestamp
from ..workspace import Workspace, atomic_write_json, digest_json, new_run_id
from .contracts import EvaluationError
from .development_protocol import DevelopmentProtocol
from .prepared_population import Role, Task, class_order, eligible, family, group_role, population, selection_groups

SCHEMA_VERSION = 1
PREDICTION_VERSION = 1
DETECTOR_CAPTURE = {
    DetectionModel.FASTER_RCNN: {"method": "class-aware NMS", "nms_iou": 0.5, "max_per_image": 100},
    DetectionModel.YOLO: {"method": "NMS-free one-to-one head", "max_per_image": 300},
    DetectionModel.RF_DETR: {"method": "sigmoid query/class top-k", "max_per_image": 300},
}
ANOMALY_SCORE_DETAILS = {
    AnomalyModel.PATCHCORE: "weighted nearest-neighbor distance, nonnegative with no fixed upper bound",
    AnomalyModel.EFFICIENTAD: "maximum of the combined squared-error maps with score normalization disabled",
    AnomalyModel.DINOMALY: "mean of the top 1% of the smoothed cosine-distance map; finite backend scores",
}


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    score_floor: float = Field(default=0.001, ge=0.001, lt=1)
    confidence: float = Field(default=0.25, ge=0.001, le=1)
    match_iou: float = Field(default=0.5, gt=0, le=1)
    anomaly_threshold: float | None = None
    error_limit: int = Field(default=20, ge=0, le=1000)
    warmup: int = Field(default=0, ge=0, le=100)
    bootstrap_replicates: int = Field(default=0, ge=0, le=2000)
    bootstrap_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def check_floor(self):
        if self.confidence < self.score_floor:
            raise ValueError("Detection confidence must be at least the capture floor.")
        return self


@dataclass(frozen=True)
class Request:
    workspace: Workspace
    run: str
    draft: str
    dataset_id: str
    artifact_sha256: str
    role: Role
    profile: Profile
    resources: ResourceSettings
    output: str
    checkpoint: Literal["best", "last"] | None = None
    reuse: str | None = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _code_files(paths) -> dict:
    root = Path(__file__).parents[1]
    return {path: sha256((root / path).read_bytes().replace(b"\r\n", b"\n")) for path in sorted(set(paths))}


def read_draft(workspace: Workspace, draft: str, dataset_id: str) -> PreparedDataset:
    if not draft.startswith("data/interim/") or not _hash(dataset_id):
        raise EvaluationError("Expected a Workspace data/interim draft and a lowercase SHA-256 dataset identity.")
    return PreparedDataset(workspace, draft, expected_identity=dataset_id)


def _output_path(workspace: Workspace, reference: str, *, writable: bool = False) -> Path:
    if not reference.startswith("outputs/"):
        raise EvaluationError("Evaluation artifacts must be inside Workspace outputs/.")
    return workspace.path(reference, writable=writable)


def seal(body: dict) -> dict:
    return {**body, "artifact_fingerprint": digest_json(body)}


def read_artifact(workspace: Workspace, reference: str, kind: str | None = None) -> dict:
    try:
        artifact = json.loads(_output_path(workspace, reference).read_bytes())
        fingerprint = artifact.pop("artifact_fingerprint")
        if (artifact["schema_version"] != SCHEMA_VERSION or digest_json(artifact) != fingerprint
                or (kind is not None and artifact["kind"] != kind)):
            raise ValueError
        json.dumps(artifact, allow_nan=False)
        return {**artifact, "artifact_fingerprint": fingerprint}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise EvaluationError("Evaluation artifact is unreadable, has the wrong kind, or failed its fingerprint check.") from None


def publish(workspace: Workspace, output: str, body: dict) -> Path:
    target = _output_path(workspace, f"{output}/{body['id']}/{body['kind']}.json", writable=True)
    target.parent.mkdir(parents=True, exist_ok=False)
    atomic_write_json(target, seal(body))
    return target


def source_evaluation(workspace: Workspace, artifact: dict) -> dict:
    report = read_artifact(workspace, artifact["source_evaluation"], "evaluation")
    if (report["status"] != "completed" or report["artifact_fingerprint"] != artifact["evaluation_fingerprint"]
            or report["dataset_identity"] != artifact["dataset_identity"]
            or report["protocol"]["role"] != artifact["role"] or report["score_contract"] != artifact["score_contract"]
            or report["protocol"].get("development_protocol_identity") != artifact.get("development_protocol_identity")
            or report["population"] != artifact["population"]):
        raise EvaluationError("The recorded source evaluation differs from the derived artifact contract.")
    return report


class ModelSource(NamedTuple):
    run: Path
    name: AnomalyModel | ClassificationModel | DetectionModel
    task: Task
    module: str
    factory: ModuleType
    metadata: dict
    checkpoint: str
    run_sha256: str
    checkpoint_record: dict


def verify_model_source(workspace: Workspace, reference: str, dataset_id: str, artifact_sha256: str,
                        checkpoint: Literal["best", "last"] | None) -> ModelSource:
    from ..models.checkpoint import _path, _verify

    run = workspace.path(reference)
    raw = workspace.path(f"{reference}/run.json").read_bytes()
    try:
        model = json.loads(raw)["model"]["id"]
        if model in ClassificationModel._value2member_map_:
            name, task, module = ClassificationModel(model), Task.CLASSIFICATION, "roi"
        elif model in DetectionModel._value2member_map_:
            name, task, module = DetectionModel(model), None, "detection"
        else:
            name, task, module = AnomalyModel(model), Task.ANOMALY, "anomaly"
        predictor_module = import_module(f"..models.{module}.prediction", __package__)
        metadata = predictor_module.read_run(run)
        contract = metadata["contract"]
        if (metadata["status"] != "completed"
                or any(contract["model"].get(key) != value for key, value in metadata["model"].items())
                or digest_json(contract) != metadata["contract_fingerprint"]):
            raise EvaluationError("Evaluation requires a verified completed Architecture D run.")
        if metadata["dataset_identity"] != contract["dataset_identity"] or contract["dataset_identity"] != dataset_id:
            raise EvaluationError("Evaluation requires the run's PreparedDataset identity to verify Train isolation.")
        if task is None:
            task = Task(contract["task"])
            if family(task) != "detection":
                raise ValueError
        if task != Task.ANOMALY and contract["class_order"] != list(class_order(task)):
            raise EvaluationError("The run's class order is incompatible with the evaluation task.")
        checkpoint = checkpoint or ("last" if task == Task.ANOMALY else "best")
        record = metadata["checkpoints"][checkpoint]
        if not _hash(artifact_sha256) or record["sha256"] != artifact_sha256:
            raise EvaluationError("Checkpoint does not match the required SHA-256 pin.")
        with _path(run, record).open("rb") as stream:
            _verify(stream, record, family(task).title())
        if workspace.path(f"{reference}/run.json").read_bytes() != raw:
            raise EvaluationError("The training run changed during verification.")
    except FileNotFoundError:
        raise EvaluationError("The prepared model checkpoint is missing.") from None
    except (KeyError, TypeError, ValueError, OSError):
        raise EvaluationError("Unusable prepared model run or checkpoint reference.") from None
    return ModelSource(run, name, task, module, predictor_module, metadata, checkpoint, sha256(raw), record)


def model_score_contract(source: ModelSource, reference: str, score_floor: float) -> tuple[dict, dict]:
    """Build the score identity shared by prepared evaluation and online inspection."""
    _, name, task, module, _, metadata, checkpoint, _, artifact = source
    contract = metadata["contract"]
    backend_path = REGISTRY[name].module.replace(".", "/")
    prediction_code = _code_files([
        "evaluation/prepared.py", "evaluation/prepared_population.py", "data/prepared_dataset.py",
        "models/registry.py", "models/checkpoint.py", f"models/{backend_path}.py", f"models/{module}/prediction.py",
        f"models/{module}/data.py",
    ])
    capture = {"score_floor": score_floor, "postprocessing": DETECTOR_CAPTURE[name]
               } if family(task) == "detection" else {}
    model = {"id": str(name), "family": family(task), "checkpoint": checkpoint, "sha256": artifact["sha256"],
             "reference": f"{reference}/{artifact['path']}", "format": metadata["checkpoint_format"],
             "contract_fingerprint": metadata["contract_fingerprint"]}
    score_contract = {
        "prediction_version": PREDICTION_VERSION, "model": {k: v for k, v in model.items() if k != "reference"},
        "task": task, "class_order": list(class_order(task)), "preprocessing": contract["preprocessing"],
        "backend_model": contract["model"], "backend_settings": contract.get("model_settings"),
        "capture": capture, "code": prediction_code,
        "score": {
            "classification": "raw logits and softmax in class order",
            "detection": "backend per-box confidence in [0,1] after native candidate filtering",
            "anomaly": "native raw score, higher indicates more anomalous, no common probability or range",
        }[family(task)],
    }
    if task == Task.ANOMALY:
        score_contract["anomaly_score_definition"] = ANOMALY_SCORE_DETAILS[name]
    return model, score_contract


def _runtime(name, resources: ResourceSettings) -> dict:
    import torch

    if resources.precision not in ("fp32", "auto"):
        raise EvaluationError("The evaluation predictors use fp32. Set resource precision to fp32 or auto.")
    backend = REGISTRY[name]
    device = resolve_torch_device(torch, resources.device, backend.devices)
    return {
        "device": device, "precision": "fp32", "batch_size": 1,
        "libraries": backend.versions(), "python": platform.python_version(), "platform": platform.system(),
        "machine": platform.machine(), "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "cuda_build": torch.version.cuda,
        "cuda_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def _budget(resources: ResourceSettings, device: str, started: float) -> None:
    if resources.time_budget_seconds is not None and perf_counter() - started >= resources.time_budget_seconds:
        raise EvaluationError("Evaluation exceeded its time budget.")
    if resources.memory_budget_mib is not None:
        import torch

        from ..environment.monitor import _rss

        memory = torch.cuda.max_memory_reserved(device) if device.startswith("cuda") else _rss()
        if memory is None or memory > resources.memory_budget_mib * MIB:
            raise EvaluationError("Evaluation exceeded its memory budget or memory monitoring is unavailable.")


def _base_record(dataset, member, task, role) -> dict:
    source = member.source
    return {
        "sample_id": member.key(task), "object_id": None if family(task) == "detection" else source.object_id,
        "source_image_id": source.image_id, "group_id": source.group_id,
        "supplier_split": source.provider_split, "evaluation_role": role.value, "research_role": source.draft_split,
        "original_image": dataset._source_reference(source, source.image),
        "prediction_input": member.path.relative_to(dataset.workspace.root).as_posix(),
        "original_size": list(member.size),
        "targets": [{"object_id": item.object_id, "class_id": index, "condition": item.object_state,
                     "family": item.family_target, "box": list(item.bbox_xyxy), "crop_box": list(item.crop_xyxy)}
                    for item, index in zip(member.targets, member.classes, strict=True)],
        "cohort": member.cohort,
    }


def _input_pixels(member, base, workspace, task):
    from PIL import Image

    path = workspace.path(base["prediction_input"])
    expected = member.source.image_sha256 if family(task) == "detection" else member.source.crop_sha256
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise EvaluationError("Evaluation image or RGB crop differs from its PreparedDataset fingerprint.")
        stream.seek(0)
        with Image.open(stream) as image:
            if image.size != member.size:
                raise EvaluationError("Evaluation input geometry differs from the PreparedDataset.")
            if family(task) != "detection" and (image.mode != "RGB" or image.format != "PNG" or image.n_frames != 1):
                raise EvaluationError("Expected a prepared single-frame RGB PNG crop.")
            return image.convert("RGB")


def _predict(predictor, image, task, key, floor) -> dict:
    if family(task) == "detection":
        result = predictor.predict(image, key, score_floor=floor)
        if result.request_id != key or result.task != task:
            raise EvaluationError("Detector returned the wrong request or task.")
        return {
            "detections": [asdict(item) for item in result.detections],
            "class_order": list(result.class_order), "coordinate_metadata": asdict(result.preprocessing),
        }
    result = predictor.predict(image, key)
    if result.roi_id != key:
        raise EvaluationError("Predictor returned the wrong ROI.")
    if task == Task.CLASSIFICATION:
        return {
            "class_order": list(result.class_order), "raw_logits": result.logits, "raw_class_scores": result.class_scores,
            "predicted_class_id": max(range(len(result.logits)), key=result.logits.__getitem__),
        }
    return {"raw_anomaly_score": result.raw_score, "anomaly_map": None, "map_size": result.map_size,
            "coordinate_metadata": {**asdict(result.transform), "scale_xy": result.transform.scale_xy}}


def _validate_record(row: dict, base: dict, task: Task, floor: float) -> None:
    if any(row.get(key) != value for key, value in base.items()):
        raise EvaluationError("Prediction metadata disagrees with the evaluation population.")
    classes = list(class_order(task))
    if task != Task.ANOMALY and row["class_order"] != classes:
        raise EvaluationError("Prediction class order differs from the task.")
    if task == Task.CLASSIFICATION:
        logits, scores = row["raw_logits"], row["raw_class_scores"]
        if (len(logits) != len(classes) or len(scores) != len(classes) or not all(map(isfinite, logits))
                or not all(0 <= value <= 1 for value in scores)
                or not isclose(sum(scores), 1, abs_tol=1e-6)
                or row["predicted_class_id"] != max(range(len(logits)), key=logits.__getitem__)):
            raise EvaluationError("Classifier returned invalid logits, scores or class.")
        maximum = max(logits)
        exponentials = [exp(value - maximum) for value in logits]
        total = sum(exponentials)
        if any(not isclose(score, value / total, abs_tol=1e-6) for score, value in zip(scores, exponentials, strict=True)):
            raise EvaluationError("Classifier scores disagree with the raw logits.")
    else:
        transform = row["coordinate_metadata"]
        if list(transform["original_size"]) != base["original_size"] or min(transform["input_size"]) < 1:
            raise EvaluationError("Prediction coordinate metadata disagrees with the input geometry.")
        if task == Task.ANOMALY:
            if not isfinite(row["raw_anomaly_score"]) or row["anomaly_map"] is not None or min(row["map_size"]) < 1:
                raise EvaluationError("Anomaly predictor returned an invalid score or map reference.")
        else:
            width, height = base["original_size"]
            for pred in row["detections"]:
                x0, y0, x1, y1 = pred["box"]
                category = pred["class_id"]
                if (type(category) is not int or not 0 <= category < len(classes) or pred["class_name"] != classes[category]
                        or not floor <= pred["score"] <= 1 or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
                    raise EvaluationError("Detection prediction contains invalid coordinates, class or score.")


def prediction_rows(workspace: Workspace, report: dict) -> list[dict]:
    if report["status"] != "completed":
        raise EvaluationError("A completed evaluation is required.")
    if report["score_contract"]["prediction_version"] != PREDICTION_VERSION:
        raise EvaluationError("Unsupported prediction contract version.")
    record = report["predictions"]
    path = _output_path(workspace, record["path"])
    if path.name != "predictions.jsonl" or not _hash(record["sha256"]):
        raise EvaluationError("Invalid prediction artifact reference.")
    try:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise EvaluationError("Prediction artifact SHA-256 mismatch.")
            stream.seek(0)
            rows = [json.loads(line, parse_constant=_invalid_json_constant) for line in stream]
    except (OSError, ValueError):
        raise EvaluationError("Prediction records are unreadable.") from None
    ids = [row["sample_id"] for row in rows]
    if (len(rows) != record["count"] or len(rows) != report["population"]["samples"] or ids != sorted(set(ids))
            or digest_json([[row["sample_id"], row["source_image_id"], row["group_id"]] for row in rows])
            != report["population"]["fingerprint"]):
        raise EvaluationError("Prediction records do not cover the evaluation population exactly once.")
    task, role = Task(report["protocol"]["task"]), Role(report["protocol"]["role"])
    for row in rows:
        if row["evaluation_role"] != role or row["research_role"] != "validation":
            raise EvaluationError("Prediction record role differs from the evaluation protocol.")
        if role != Role.RESEARCH and group_role(row["group_id"]) != role:
            raise EvaluationError("Prediction group is outside the recorded development partition.")
        for field in ("original_image", "prediction_input"):
            if field in row:
                Workspace.relative_parts(row[field])
        _validate_record(row, row, task, report["score_contract"]["capture"].get("score_floor", 0))
    return rows


def _invalid_json_constant(_value):
    raise ValueError("Invalid JSON constant.")


def _inference(request, attempt, dataset, members, bases, source, runtime, task, progress, check_budget):
    import torch

    run, _, _, _, predictor_module, _, checkpoint, _, _ = source
    device = runtime["device"]
    options = {"device": device, "expected_sha256": request.artifact_sha256}
    if task != Task.ANOMALY:
        options["checkpoint"] = checkpoint

    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    start = perf_counter()
    predictor = predictor_module.load_predictor(run, **options)
    synchronize()
    load_seconds = perf_counter() - start
    check_budget()
    warmup_seconds = 0.0
    floor = request.profile.score_floor
    if request.profile.warmup:
        pixels = _input_pixels(members[0], bases[0], request.workspace, task)
        start = perf_counter()
        for _ in range(request.profile.warmup):
            check_budget()
            _predict(predictor, pixels, task, bases[0]["sample_id"], floor)
        synchronize()
        warmup_seconds = perf_counter() - start
    path = request.workspace.path(f"{attempt}/predictions.jsonl", writable=True)
    elapsed = 0.0
    records = []
    input_dimensions = set()
    if progress:
        progress("predict", 0, len(members))
    with path.open("xb") as stream:
        for index, (member, base) in enumerate(zip(members, bases, strict=True), 1):
            check_budget()
            pixels = _input_pixels(member, base, dataset.workspace, task)
            start = perf_counter()
            output = _predict(predictor, pixels, task, base["sample_id"], floor)
            synchronize()
            elapsed += perf_counter() - start
            row = {**base, **output}
            _validate_record(row, base, task, floor)
            transform = row.get("coordinate_metadata")
            dimensions = transform["input_size"] if transform else [predictor.preprocessing.image_size] * 2
            input_dimensions.add(tuple(dimensions))
            stream.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())
            records.append(row)
            if progress:
                progress("predict", index, len(members))
        stream.flush()
        os.fsync(stream.fileno())
    return records, {"path": f"{attempt}/predictions.jsonl", "sha256": _sha_file(path), "count": len(records)}, {
        **runtime, "model_load_seconds": load_seconds, "warmup_calls": request.profile.warmup,
        "warmup_seconds": warmup_seconds, "samples": len(records), "predictor_seconds": elapsed,
        "mean_latency_ms": elapsed * 1000 / len(records), "samples_per_second": len(records) / elapsed,
        "input_dimensions": sorted(input_dimensions), "timing_scope": "predictor call including transform and device transfer",
    }


def evaluate(request: Request, progress: Progress | None = None) -> Path:
    started = perf_counter()
    identity = new_run_id()
    attempt = f"{request.output}/{identity}"
    report_path = _output_path(request.workspace, f"{attempt}/evaluation.json", writable=True)
    report_path.parent.mkdir(parents=True, exist_ok=False)
    base = {"schema_version": SCHEMA_VERSION, "kind": "evaluation", "id": identity, "started_at": timestamp(),
            "role": request.role, "requested_run": request.run, "requested_dataset": request.draft,
            "expected_dataset_identity": request.dataset_id, "expected_checkpoint_sha256": request.artifact_sha256}
    failed_at = "verification"

    def stage(value: str) -> None:
        nonlocal failed_at
        failed_at = value

    with RunStore(report_path.parent.parent, identity).lock():
        try:
            report = _compute(request, attempt, base, started, progress, stage)
            failed_at = "publication"
            atomic_write_json(report_path, seal({**report, "status": "completed", "finished_at": timestamp()}))
        except (Exception, KeyboardInterrupt) as exc:
            if report_path.exists():
                raise
            request.workspace.path(f"{attempt}/predictions.jsonl", writable=True).unlink(missing_ok=True)
            failure = str(exc) if isinstance(exc, EvaluationError) else type(exc).__name__
            atomic_write_json(report_path, seal({
                **base, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "failure": {"stage": failed_at, "reason": failure}, "finished_at": timestamp(),
            }))
            if isinstance(exc, KeyboardInterrupt):
                raise
            from ..data.model import DataError
            from ..models.contracts import TrainingError

            detail = str(exc) if isinstance(exc, (EvaluationError, DataError, TrainingError)) else type(exc).__name__
            if isinstance(exc, ImportError):
                detail = "Check local model and evaluation dependencies, including ict-pipeline[evaluation]."
            raise EvaluationError(f"{detail} Attempt record: {report_path}") from exc
    return report_path


def _compute(request, attempt, base, started, progress, stage) -> dict:
    from . import prepared_metrics as metrics

    workspace, profile = request.workspace, request.profile
    source = verify_model_source(workspace, request.run, request.dataset_id, request.artifact_sha256, request.checkpoint)
    run, name, task, module, _, metadata, checkpoint, run_sha, artifact = source
    contract = metadata["contract"]
    stage("population")
    dataset = read_draft(workspace, request.draft, request.dataset_id)
    development = contract.get("development")
    if development is not None and DevelopmentProtocol.build(dataset).record != development["protocol"]:
        raise EvaluationError("Training Development Protocol does not match the PreparedDataset assignment.")
    rows, inventory = eligible(dataset, task)
    exposed = selection_groups(rows, task, contract)
    members, scope = population(rows, task, request.role, exposed)
    if not members:
        raise EvaluationError("No eligible samples for this role after checkpoint-selection group isolation.")
    if development is not None and scope["checkpoint_selection_groups_excluded"]:
        raise EvaluationError("Reserved role overlaps the Run's Development Protocol Selection exposure.")
    bases = [_base_record(dataset, member, task, request.role) for member in members]
    runtime = _runtime(name, request.resources)
    check_budget = lambda: _budget(request.resources, runtime["device"], started)
    check_budget()
    model, score_contract = model_score_contract(source, request.run, profile.score_floor)
    cache_key = digest_json({
        "score_contract": score_contract, "dataset_identity": dataset.identity, "role": request.role,
        "population": scope["fingerprint"], "inputs": digest_json(bases), "runtime": runtime,
    })
    if request.reuse:
        stage("prediction_reuse")
        previous = read_artifact(workspace, request.reuse, "evaluation")
        if previous.get("prediction_key") != cache_key:
            raise EvaluationError("Prediction reuse requires identical artifact, dataset, population, capture and runtime.")
        records = prediction_rows(workspace, previous)
        for row, fields in zip(records, bases, strict=True):
            _validate_record(row, fields, task, profile.score_floor)
        predictions = previous["predictions"]
        timing = {"reused_from": previous["id"], "inference_calls": 0}
    else:
        stage("inference")
        records, predictions, timing = _inference(request, attempt, dataset, members, bases, source, runtime, task,
                                                 progress, check_budget)
    if len(records) != len(members) or _sha_file(workspace.path(f"{request.run}/run.json")) != run_sha:
        raise EvaluationError("Prediction count or training run identity changed during evaluation.")
    stage("metrics")
    if task == Task.CLASSIFICATION:
        result = metrics.classification(records)
        operating = {}
    elif task == Task.ANOMALY:
        result = metrics.anomaly(records, profile.anomaly_threshold)
        operating = {"raw_threshold": profile.anomaly_threshold}
    else:
        result = metrics.detection(records, task, profile)
        operating = result["matching"]
    result["group_interval"] = metrics.group_interval(records, task, profile) if profile.bootstrap_replicates else None
    detection = family(task) == "detection"
    field = "box" if detection else "crop_box"
    sizes = [(x1 - x0, y1 - y0) for row in bases for gt in row["targets"] for x0, y0, x1, y1 in (gt[field],)]
    inventory["evaluated_size"] = {
        "geometry": "original-image bounding box" if detection else "RGB crop",
        "width": metrics.distribution(width for width, _ in sizes),
        "height": metrics.distribution(height for _, height in sizes),
        "aspect_ratio": metrics.distribution(width / height for width, height in sizes),
    }
    review = metrics.error_review(records, task, profile)
    check_budget()
    return {
        **base, "model": model, "training_run": {"id": run.name, "run_json_sha256": run_sha,
        "dataset_identity": contract["dataset_identity"], "cohorts": contract["cohorts"], "stage": contract["stage"],
        "selection_group_fingerprint": digest_json(sorted(exposed)), "training_seed": contract["profile"].get("seed"),
        **({"development": development} if development is not None else {}),
        **({"auxiliary_exposure": metadata["auxiliary_exposure"]} if "auxiliary_exposure" in metadata else {})},
        "dataset_identity": dataset.identity, "population": scope, "score_contract": score_contract,
        "profile": profile.model_dump(), "requested_resources": request.resources.model_dump(), "runtime": runtime,
        "prediction_key": cache_key, "predictions": predictions, "timing": timing, "metrics": result,
        "cohort_statistics": inventory, "error_review": review, "research_only": True,
        "protocol": {"role": request.role, "task": task, "target_mapping": list(class_order(task)),
                     **({"development_protocol_identity": development["protocol"]["identity"]}
                        if development is not None else {}),
                     "partition": scope["partition"], "operating": operating, "metrics_version": metrics.METRICS_VERSION,
                     "metric_code": _code_files(["evaluation/prepared_metrics.py", "evaluation/metrics.py",
                                                  "models/roi/metrics.py"]),
                     "numeric_libraries": {package: version(package) for package in ("numpy", "scikit-learn", "scipy")},
                     "bootstrap": [profile.bootstrap_replicates, profile.bootstrap_seed]},
    }


def compare(workspace: Workspace, references: tuple[str, ...]) -> dict:
    if len(references) < 2:
        raise EvaluationError("Provide at least two completed prepared evaluation reports.")
    reports = [read_artifact(workspace, reference, "evaluation") for reference in references]
    if any(report["status"] != "completed" for report in reports):
        raise EvaluationError("Comparison requires completed evaluations.")
    first = reports[0]
    for report in reports[1:]:
        if (report["model"]["family"], report["dataset_identity"], report["population"]["fingerprint"], report["protocol"]) != (
            first["model"]["family"], first["dataset_identity"], first["population"]["fingerprint"], first["protocol"]
        ):
            raise EvaluationError("Incompatible model family, dataset identity, population, role, task or metric/policy protocol.")
    return {"dataset_identity": first["dataset_identity"], "population_fingerprint": first["population"]["fingerprint"],
            "protocol": first["protocol"], "research_only": True, "evaluations": [
                {"id": report["id"], "model": report["model"], "preprocessing": report["score_contract"]["preprocessing"],
                 "metrics": report["metrics"], "timing": report["timing"]} for report in reports
            ]}
