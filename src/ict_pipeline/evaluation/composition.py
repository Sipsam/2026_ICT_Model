"""Frozen development comparisons using shared detector and predicted ROI artifacts."""

from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config.settings import ResourceSettings
from ..data.prepared_dataset import _classification_target, _cohort
from ..inspection.visual_artifacts import _train_and_selection
from ..inspection.visual_config import ArtifactReference, FusionPolicy, SHA256
from ..inspection.visual_geometry import extract_roi, roi_contract
from ..models.anomaly.adapter import isolated_seed
from ..pipeline.store import RunStore, timestamp
from ..workspace import Workspace, atomic_write_json, digest_json
from . import prepared_metrics as metrics
from .contracts import MAX_DETECTIONS, EvaluationError
from .development_protocol import DevelopmentProtocol
from .metrics import box_iou
from .prepared import (
    DETECTOR_CAPTURE, Profile, _base_record, _budget, _code_files, _input_pixels, _output_path,
    _predict, _runtime, _sha_file, _validate_record, model_score_contract, prediction_rows, read_artifact,
    read_draft, seal, verify_model_source,
)
from .prepared_population import Role, Task, class_order, eligible, population

PROFILE = Profile()
FUSION = FusionPolicy(detection_raw_floor=PROFILE.score_floor, roi_raw_floor=PROFILE.confidence,
                      max_rois=MAX_DETECTIONS)
MATCHING = {
    "iou": PROFILE.match_iou, "confidence": PROFILE.confidence,
    "order": "score descending, native index ascending",
    "matching": "class agnostic one-to-one, highest IoU then last target index",
    "ambiguous": "exclude from score fitting and paired diagnostics when a prediction overlaps multiple targets at IoU >= 0.50",
    "unmatched": "unknown background; overlapping unmatched predictions count as duplicates",
    "annotation": "existing inspection_region eligibility excludes pending and review-only images",
}
DIAGNOSTIC = {
    "classification": "six-class argmax",
    "anomaly": "maximum matched defect sensitivity at at most 5% matched supplier-normal flags",
    "anomaly_max_normal_fpr": 0.05, "seed": 0,
    "selection": "Pareto: maximize automatic recall, blocked recall and correct types; minimize supplier-normal flags, review and integrated p95",
    "primary": "maximize blocked recall, then correct types, then minimize supplier-normal flags and integrated p95",
    "runtime": "same 32 evenly spaced Selection images in stable image ID order, three warmups, synchronized CUDA, FP32 batch 1",
}


class Candidates(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    draft: str
    dataset_identity: SHA256
    development_protocol_identity: SHA256
    group_assignment_fingerprint: SHA256
    detectors: dict[str, ArtifactReference] = Field(min_length=1)
    classifiers: dict[str, ArtifactReference] = Field(min_length=1)
    anomalies: dict[str, ArtifactReference] = Field(min_length=1)
    supplemental: tuple[ArtifactReference, ...] = ()

    @model_validator(mode="after")
    def distinct(self):
        names = [*self.detectors, *self.classifiers, *self.anomalies]
        if len(set(names)) != len(names) or any(not name or len(name) > 64 for name in names):
            raise ValueError("Composition candidate names must be distinct and between 1 and 64 characters.")
        return self


@dataclass
class Candidate:
    report: dict
    source: object
    rows: list[dict]
    exposure: dict
    groups: set[str]


@dataclass
class Study:
    workspace: Workspace
    config: Candidates
    dataset: object
    protocol: DevelopmentProtocol
    candidates: dict[str, Candidate]
    directory: str

    @classmethod
    def load(cls, workspace, config, directory):
        dataset = read_draft(workspace, config.draft, config.dataset_identity)
        protocol = DevelopmentProtocol.build(dataset)
        if (protocol.record["identity"] != config.development_protocol_identity
                or protocol.record["group_assignment_fingerprint"] != config.group_assignment_fingerprint):
            raise EvaluationError("Study protocol or group assignment does not match the PreparedDataset.")
        candidates = {}
        pools = {}
        entries = [(name, pin, task) for pins, task in (
            (config.detectors, Task.REGION), (config.classifiers, Task.CLASSIFICATION),
            (config.anomalies, Task.ANOMALY),
        ) for name, pin in pins.items()]
        entries.extend((f"supplemental-{i}", pin, None) for i, pin in enumerate(config.supplemental))
        for name, pin, task in entries:
            report = read_artifact(workspace, pin.reference, "evaluation")
            if (report["artifact_fingerprint"] != pin.sha256 or report["protocol"]["role"] != Role.SELECTION
                    or report["protocol"]["development_protocol_identity"] != protocol.record["identity"]
                    or report["dataset_identity"] != dataset.identity):
                raise EvaluationError(f"Historical Selection identity differs for {name}.")
            source = verify_model_source(workspace, report["requested_run"], dataset.identity, report["model"]["sha256"],
                                         report["model"]["checkpoint"])
            if ((task is not None and task != source.task) or source.task != report["protocol"]["task"]
                    or source.run_sha256 != report["training_run"]["run_json_sha256"]
                    or source.metadata["contract"]["stage"] not in ("full", "fit")):
                raise EvaluationError(f"Historical Full/Fit training source differs for {name}.")
            expected_model, score = model_score_contract(source, report["requested_run"], PROFILE.score_floor)
            if (expected_model != report["model"]
                    or any(value != report["score_contract"].get(key) for key, value in score.items() if key != "code")):
                raise EvaluationError(f"Historical Selection score contract differs for {name}.")
            train, selection, exposure = _train_and_selection(dataset, protocol, source)
            if (exposure["protocol_identity"] != protocol.record["identity"]
                    or (task is not None and exposure["auxiliary"] is not None)):
                raise EvaluationError(f"System exposure cannot be established for {name}.")
            if source.task not in pools:
                pools[source.task], _ = eligible(dataset, source.task)
            members, scope = population(pools[source.task], source.task, Role.SELECTION, selection)
            rows = prediction_rows(workspace, report)
            if scope != report["population"] or len(members) != len(rows):
                raise EvaluationError(f"Historical Selection population differs for {name}.")
            for member, row in zip(members, rows, strict=True):
                _validate_record(row, _base_record(dataset, member, source.task, Role.SELECTION),
                                 source.task, PROFILE.score_floor)
            candidates[name] = Candidate(report, source, rows, exposure, train | selection)
        return cls(workspace, config, dataset, protocol, candidates, directory)

    def cohort(self, role, names):
        if role not in (Role.SELECTION, Role.CALIBRATION, Role.POLICY):
            raise EvaluationError("Composition evaluation requires a named development role.")
        rows, inventory = eligible(self.dataset, Task.REGION)
        members, scope = population(rows, Task.REGION, role, set())
        groups = {member.source.group_id for member in members}
        if not members or (role != Role.SELECTION and any(groups & self.candidates[name].groups for name in names)):
            raise EvaluationError("Composition population is empty or overlaps system Train/Selection exposure.")
        return members, scope, inventory

    def freeze(self, *, create=False):
        _, scope, inventory = self.cohort(Role.SELECTION, ())
        contract = {
            "configuration": self.config.model_dump(mode="json"),
            "population": scope, "eligibility": inventory, "matching": MATCHING, "diagnostic": DIAGNOSTIC,
            "capture": {name: DETECTOR_CAPTURE[self.candidates[name].source.name] for name in self.config.detectors},
            "profile": PROFILE.model_dump(), "roi": roi_contract(FUSION),
            "runtime": "FP32 batch 1, isolated seed 0, synchronized predictor calls",
            "code": _code_files(["evaluation/composition.py", "evaluation/composition_metrics.py",
                                 "evaluation/prepared_metrics.py", "evaluation/metrics.py",
                                 "inspection/visual.py", "inspection/visual_geometry.py"]),
            "sources": {name: {"model": candidate.report["model"], "evaluation": candidate.report["artifact_fingerprint"],
                               "exposure": candidate.exposure, "metrics": candidate.report["metrics"]}
                        for name, candidate in self.candidates.items()},
        }
        body = {"schema_version": 1, "kind": "composition_protocol", "contract": contract}
        return _fixed(self.workspace, self.directory, "protocol", body, create)


def _fixed(workspace, directory, name, body, create):
    reference = f"{directory}/{name}.json"
    path = _output_path(workspace, reference, writable=create)
    if create:
        with RunStore(path.parent, name).lock():
            if not path.exists():
                atomic_write_json(path, seal({**body, "created_at": timestamp()}))
    stored = read_artifact(workspace, reference, body["kind"])
    if any(stored.get(key) != value for key, value in seal(body).items() if key != "artifact_fingerprint"):
        # Round-trip tuples to their persisted JSON representation.
        if digest_json({key: stored.get(key) for key in body}) != digest_json(body):
            raise EvaluationError("Frozen composition artifact differs. Use a separate output directory.")
    return stored


def _cache_reference(directory, key):
    return f"{directory}/cache/{digest_json(key)}"


def _cache(study, key, bases, validate, predict=None):
    reference = _cache_reference(study.directory, key)
    path = _output_path(study.workspace, f"{reference}/predictions.json", writable=predict is not None)
    with RunStore(path.parent.parent, path.parent.name).lock():
        hit = path.exists()
        if not hit:
            if predict is None:
                raise EvaluationError("Required composition predictions have not been collected.")
            rows, timing = predict()
        else:
            artifact = read_artifact(study.workspace, f"{reference}/predictions.json", "composition_predictions")
            if digest_json(artifact["key"]) != digest_json(key):
                raise EvaluationError("Composition prediction cache key differs.")
            rows, timing = artifact["rows"], artifact["timing"]
        if len(rows) != len(bases):
            raise EvaluationError("Composition prediction cache has incomplete coverage.")
        for row, base in zip(rows, bases, strict=True):
            validate(row, base)
        if not hit:
            artifact = seal({"schema_version": 1, "kind": "composition_predictions", "key": key, "rows": rows,
                             "timing": timing, "count": len(rows), "created_at": timestamp()})
            atomic_write_json(path, artifact)
        elif artifact["count"] != len(rows):
            raise EvaluationError("Composition prediction cache row count differs.")
    return rows, {"reference": f"{reference}/predictions.json", "fingerprint": artifact["artifact_fingerprint"],
                  "hit": hit, "count": len(rows), "timing": timing}


def _measure(study, candidate, resources, runtime, inputs, progress):
    import torch

    source = candidate.source
    device = runtime["device"]
    synchronize = lambda: torch.cuda.synchronize(device) if device.startswith("cuda") else None
    started = perf_counter()
    options = {} if source.task == Task.ANOMALY else {"checkpoint": source.checkpoint}
    with isolated_seed(0, device):
        predictor = source.factory.load_predictor(source.run, device=device,
                                                 expected_sha256=source.checkpoint_record["sha256"], **options)
    synchronize()
    load_seconds = perf_counter() - started
    previous_image, pixels = None, None
    records = []
    failures = Counter()
    for index, (member, base, roi) in enumerate(inputs, 1):
        _budget(resources, device, started)
        before = perf_counter()
        stage = "input"
        try:
            if member.source.image_id != previous_image:
                previous_image = None
                pixels = _input_pixels(member, base if roi is None else base["image"], study.workspace, Task.REGION)
                previous_image = member.source.image_id
            stage = "predict"
            image = pixels if roi is None else pixels.crop(roi.crop_bounds)
            before = perf_counter()
            if source.task == Task.REGION:
                native, transform = predictor.capture(image, base["sample_id"], score_floor=PROFILE.score_floor)
                detection = predictor.from_capture(native, transform, base["sample_id"], PROFILE.score_floor)
                result = {"detections": [asdict(item) for item in detection.detections],
                          "coordinate_metadata": asdict(transform), "class_order": list(detection.class_order),
                          "native_candidates": [{"box": list(box), "class_id": int(category), "score": float(score)}
                                                for box, category, score in native]}
            else:
                result = _predict(predictor, image, source.task, base["sample_id"], PROFILE.score_floor)
            synchronize()
            _validate_record({**base, **result}, base, source.task, PROFILE.score_floor)
            row = {"status": "completed", **result}
        except (RuntimeError, ValueError, OSError, EvaluationError) as exc:
            failures[stage] += 1
            row = {"status": "failed", "failure": {"stage": stage, "type": type(exc).__name__}}
        records.append({**base, **row, "seconds": perf_counter() - before})
        if progress and (index % 250 == 0 or index == len(inputs)):
            progress(candidate.report["model"]["id"], index, len(inputs))
    if _sha_file(source.run / "run.json") != source.run_sha256:
        raise EvaluationError("Training metadata changed during composition prediction.")
    if records and len(records) == sum(failures.values()):
        raise EvaluationError(f"Every input failed in {candidate.report['model']['id']} composition prediction: {dict(failures)}.")
    return records, {"model_load_seconds": load_seconds, "elapsed_seconds": perf_counter() - started,
                     "predictor_seconds": sum(row["seconds"] for row in records), "failures": dict(failures)}


def _validate(row, base, task):
    if any(digest_json(row.get(key)) != digest_json(value) for key, value in base.items()):
        raise EvaluationError("Composition cache row identity differs.")
    if not isfinite(row["seconds"]) or row["seconds"] < 0:
        raise EvaluationError("Invalid prediction timing.")
    if row["status"] == "completed":
        # The JSON representation has already verified the base including nested geometry.
        _validate_record(row, {key: row[key] for key in base}, task, PROFILE.score_floor)
    elif row["status"] != "failed" or not row.get("failure"):
        raise EvaluationError("Invalid composition execution status.")


def match_image(row):
    predictions = metrics.detection_candidates(row, PROFILE.confidence, per_class=False) if row["status"] == "completed" else []
    matches = metrics.detection_matches(row, predictions, PROFILE.match_iou, class_aware=False)
    details = []
    for prediction, match in zip(predictions, matches, strict=True):
        overlaps = [i for i, target in enumerate(row["targets"]) if box_iou(prediction["box"], target["box"]) >= PROFILE.match_iou]
        details.append({
            "prediction": prediction, "target": match,
            "state": ("ambiguous" if len(overlaps) > 1 else "matched") if match is not None else
                     "duplicate" if overlaps else "unmatched",
        })
    return details


def capture(study, detector, roles: tuple[Role, ...], names, resources: ResourceSettings, *, collect, progress=None):
    source = study.candidates[detector]
    specs = [(detector, source), *((name, study.candidates[name]) for name in names)]
    output = {}
    for role in roles:
        members, scope, _ = study.cohort(role, [detector, *names])
        bases = [_base_record(study.dataset, member, Task.REGION, role) for member in members]
        for member, base in zip(members, bases, strict=True):
            for target, sample in zip(base["targets"], member.targets, strict=True):
                target.update(classification_target=_classification_target(sample), anomaly_cohort=_cohort(sample))
        shared = {
            "dataset": study.dataset.identity, "protocol": study.protocol.record["identity"], "role": role,
            "population": scope["fingerprint"], "image_bytes": digest_json([m.source.image_sha256 for m in members]),
            "capture_code": _code_files(["evaluation/composition.py", "inspection/visual_geometry.py"]),
            "roi": roi_contract(FUSION), "matching": MATCHING, "seed": 0,
        }
        rows_by_model, receipts = {}, {}
        inputs = [(member, base, None) for member, base in zip(members, bases, strict=True)]
        matches, geometry = {}, {}
        for name, candidate in specs:
            _, score = model_score_contract(candidate.source, candidate.report["requested_run"], PROFILE.score_floor)
            runtime = _runtime(candidate.source.name, resources)
            key = {**shared, "score": score, "runtime": runtime, "run_sha256": candidate.source.run_sha256,
                   "detector_prediction": receipts.get(detector, {}).get("fingerprint")}
            rows, receipt = _cache(
                study, key, [base for _, base, _ in inputs],
                lambda row, base: _validate(row, base, candidate.source.task),
                (lambda: _measure(study, candidate, resources, runtime, inputs, progress)) if collect else None,
            )
            rows_by_model[name], receipts[name] = rows, receipt
            if name != detector:
                continue
            inputs = []
            for member, row, base in zip(members, rows, bases, strict=True):
                image_id = row["source_image_id"]
                matches[image_id] = match_image(row)
                geometry[image_id] = {}
                for index, event in enumerate(matches[image_id]):
                    try:
                        roi = extract_roi(event["prediction"]["box"], member.size, image_id, member.source.image_sha256,
                                          source.source.checkpoint_record["sha256"], index, FUSION)
                    except ValueError as exc:
                        event["roi_failure"] = str(exc)
                        continue
                    event["roi_id"] = roi.roi_id
                    geometry[image_id][roi.roi_id] = asdict(roi)
                    inputs.append((member, {"sample_id": roi.roi_id, "source_image_id": image_id,
                                            "group_id": row["group_id"], "evaluation_role": role, "image": base,
                                            "original_size": list(roi.roi_size), "roi": asdict(roi)}, roi))
            # Crop predictions carry image provenance, but their input consists exclusively of these crop bounds.
        output[role] = {"rows": rows_by_model, "matches": matches, "geometry": geometry, "cache": receipts, "scope": scope}
    return output
