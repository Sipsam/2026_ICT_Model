"""Compare inspection compositions and freeze the shortlist before reserved roles."""

from itertools import product
from time import perf_counter

import numpy as np

from ..environment.monitor import observe_training
from ..inspection.visual import VisualInspector
from ..inspection.visual_artifacts import ScorePolicy
from ..inspection.visual_config import DetectionReference, ModelReference, VisualConfig
from ..workspace import digest_json
from . import composition_metrics as metrics
from .composition import DIAGNOSTIC, FUSION, PROFILE, _fixed, capture
from .contracts import EvaluationError
from .prepared import _code_files, _output_path, read_artifact
from .prepared_population import Role, Task


def validated_protocol(study, *, amend_runtime=False):
    """Allow one recorded engine-only change without changing captured scores or matching."""
    reference = f"{study.directory}/protocol.json"
    original = read_artifact(study.workspace, reference, "composition_protocol")
    saved = original["contract"]
    current_code = _code_files(saved["code"])
    changed = {name for name, fingerprint in current_code.items() if fingerprint != saved["code"][name]}
    if not changed and not amend_runtime:
        return study.freeze()
    selection_path = _output_path(study.workspace, f"{study.directory}/selection.json")
    measured = any(path.name != "runtime-amendment.json" for path in selection_path.parent.glob("runtime-*.json"))
    if amend_runtime and (selection_path.exists() or measured):
        raise EvaluationError("Runtime amendments must precede the first composition benchmark.")
    from ..inspection.visual_geometry import roi_contract
    from .composition import MATCHING
    from .prepared import DETECTOR_CAPTURE

    _, scope, inventory = study.cohort(Role.SELECTION, ())
    if (changed != {"inspection/visual.py"} or saved["configuration"] != study.config.model_dump(mode="json")
            or saved["population"] != scope or saved["eligibility"] != inventory
            or saved["matching"] != MATCHING or saved["diagnostic"] != DIAGNOSTIC
            or saved["roi"] != roi_contract(FUSION) or saved["profile"] != PROFILE.model_dump()
            or saved["capture"] != {name: DETECTOR_CAPTURE[study.candidates[name].source.name]
                                    for name in study.config.detectors}):
        raise EvaluationError("The amendment must preserve the frozen population, model pins, matching and ROI capture.")
    amendment = _fixed(study.workspace, study.directory, "runtime-amendment", {
        "schema_version": 1, "kind": "composition_runtime_amendment",
        "protocol_fingerprint": original["artifact_fingerprint"],
        "old_engine_sha256": saved["code"]["inspection/visual.py"],
        "new_engine_sha256": current_code["inspection/visual.py"],
        "reason": "Native top-k at the collection floor affects ROI execution only if its retained tail meets the ROI floor.",
    }, amend_runtime)
    return {**original, "runtime_amendment_fingerprint": amendment["artifact_fingerprint"]}


def visual_config(study, names, pins=None, fusion=FUSION):
    def reference(name, cls, **extra):
        candidate = study.candidates[name]
        return cls(run=candidate.report["requested_run"], sha256=candidate.source.checkpoint_record["sha256"],
                   checkpoint=candidate.source.checkpoint, **extra, **(pins or {}).get(name, {}))

    detector, classifier, anomaly = names
    return VisualConfig(
        draft=study.config.draft, dataset_identity=study.dataset.identity,
        development_protocol_identity=study.config.development_protocol_identity,
        detector=reference(detector, DetectionReference, task="inspection_region"),
        classifier=reference(classifier, ModelReference), anomaly=reference(anomaly, ModelReference),
        fusion=fusion,
    )


class TimedPredictor:
    def __init__(self, predictor, sync):
        self.predictor = predictor
        self.sync = sync
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.predictor, name)

    def _call(self, method, *args, **kwargs):
        started = perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            self.sync()
            self.seconds += perf_counter() - started

    def capture(self, *args, **kwargs):
        return self._call(self.predictor.capture, *args, **kwargs)

    def predict(self, *args, **kwargs):
        return self._call(self.predictor.predict, *args, **kwargs)


def benchmark(study, names, resources, images, *, threshold=None, inspector=None):
    import torch

    from ..models.checkpoint import _path

    device = resources.device
    started = perf_counter()
    capture_runtime = inspector is None
    resources_record = {}
    if torch.cuda.is_available() and device in ("auto", "cuda"):
        device = "cuda:0"
    gpu = device.startswith("cuda")
    sync = lambda: torch.cuda.synchronize(device) if gpu else None
    total, stage, roi_count, failed, device_samples = [], {}, 0, 0, []
    with observe_training(device, resources_record):
        if inspector is None:
            fusion = FUSION.model_copy(update={"threshold_source": "selection-runtime",
                                               "classification_defect_raw_threshold": 0.0,
                                               "anomaly_raw_threshold": threshold})
            config = visual_config(study, names, fusion=fusion)
            sources = dict(zip(("detection", "classification", "anomaly"),
                               (study.candidates[name].source for name in names), strict=True))
            inspector = VisualInspector.from_verified(config, resources, (
                sources, {key: ScorePolicy() for key in sources}, {"research_only": True},
            ), started=started)
        sync()
        loading = perf_counter() - started if capture_runtime else None
        predictors = {name: TimedPredictor(predictor, sync) for name, predictor in inspector.predictors.items()}
        inspector = VisualInspector(inspector.config, inspector.resources, predictors, inspector.bindings, inspector.provenance)
        started = perf_counter()
        for member in images[:3]:
            inspector.inspect(member.path, member.source.image_id)
        sync()
        warmup = perf_counter() - started
        for member in images:
            before = perf_counter()
            previous = {name: predictor.seconds for name, predictor in predictors.items()}
            record = inspector.inspect(member.path, member.source.image_id).record
            sync()
            total.append(perf_counter() - before)
            roi_count += len(record["objects"])
            failed += bool(record["failures"])
            for name, predictor in predictors.items():
                stage.setdefault(name, []).append(predictor.seconds - previous[name])
            if gpu:
                free, capacity = torch.cuda.mem_get_info(device)
                device_samples.append(capacity - free)

    def latency(values):
        p50, p95 = np.quantile(values, [0.5, 0.95]) * 1000
        return {"mean_ms": float(np.mean(values) * 1000), "p50_ms": float(p50), "p95_ms": float(p95)}

    overhead = [max(0, duration - sum(values[index] for values in stage.values()))
                for index, duration in enumerate(total)]
    return {
        **resources_record, "device": device, "precision": "fp32", "batch_size": 1,
        "samples": len(images), "rois": roi_count, "roi_per_image": roi_count / len(images),
        "failed_or_partial_images": failed, "sample_sha256": digest_json([m.source.image_id for m in images]),
        "synchronized": gpu, "model_load_seconds": loading, "warmup_seconds": warmup,
        "total": latency(total), "images_per_second": len(total) / sum(total),
        "stages": {**{key: latency(values) for key, values in stage.items()},
                   "other_including_decode_roi_calibration_fusion_aggregation": latency(overhead)},
        "sampled_peak_device_memory_bytes": max(device_samples, default=None),
        "model_artifact_bytes": sum(_path(study.candidates[name].source.run,
                                          study.candidates[name].source.checkpoint_record).stat().st_size for name in names),
    }


def runtime_images(study):
    members, _, _ = study.cohort(Role.SELECTION, ())
    count = min(32, len(members))
    return [members[i * len(members) // count] for i in range(count)]


def _objectives(entry):
    score = entry["D2"]
    runtime = entry["runtime"]
    values = (score["automatic_defect_recall"], score["blocked_defect_recall"],
              score["correct_type_and_localization"], score["supplier_normal_evidence_flag_rate"],
              score["review_rate"], runtime["total"]["p95_ms"])
    if any(value is None for value in values) or runtime["failed_or_partial_images"]:
        return None
    return (*values[:3], *(-value for value in values[3:]))


def pareto(entries):
    eligible = [(tuple(entry["composition"]), objective) for entry in entries
                if (objective := _objectives(entry)) is not None]
    return [names for names, goals in eligible if not any(
        all(x >= y for x, y in zip(other, goals, strict=True)) and other != goals for _, other in eligible
    )]


def select_compositions(study, frozen, resources, progress):
    selection_path = f"{study.directory}/selection.json"
    if _output_path(study.workspace, selection_path).exists():
        report = read_artifact(study.workspace, selection_path, "composition_selection")
        if (report["protocol_fingerprint"] != frozen["artifact_fingerprint"]
                or report.get("runtime_amendment_fingerprint") != frozen.get("runtime_amendment_fingerprint")):
            raise EvaluationError("Composition selection has a different frozen protocol.")
        return _summary(study, report)
    detectors, classifiers, anomalies = study.config.detectors, study.config.classifiers, study.config.anomalies
    model_diagnostics, receipts, entries = {}, {}, []
    images = runtime_images(study)
    for detector in detectors:
        captured = capture(study, detector, (Role.SELECTION,), [*classifiers, *anomalies],
                           resources, collect=False)[Role.SELECTION]
        captures = captured["cache"]
        receipts[detector] = captures
        diagnosis = {"B": metrics.localization(captured, detector, PROFILE), "classifiers": {}, "anomalies": {}}
        model_diagnostics[detector] = diagnosis
        anomaly_thresholds = {}
        for task, models, key in ((Task.CLASSIFICATION, classifiers, "classifiers"), (Task.ANOMALY, anomalies, "anomalies")):
            for name in models:
                rows = metrics.matched_records(captured, detector, name, task)
                source = study.candidates[name]
                matched = metrics.metrics.classification(rows) if task == Task.CLASSIFICATION else metrics.metrics.anomaly(rows, None)
                diagnosis[key][name] = {
                    "matched_roi": matched, "paired": metrics.paired(rows, source.rows, task), "matched_count": len(rows),
                    "gt_roi_evaluation": source.report["artifact_fingerprint"],
                }
                if task == Task.ANOMALY:
                    search = metrics.diagnostic_threshold(rows, DIAGNOSTIC["anomaly_max_normal_fpr"])
                    diagnosis[key][name]["diagnostic_threshold"] = search
                    anomaly_thresholds[name] = search["selected"]["threshold"] if search["selected"] else None
        matches = {"schema_version": 1, "kind": "composition_matching",
                   "protocol_fingerprint": frozen["artifact_fingerprint"], "detector": detector,
                   "predictions": captures[detector]["fingerprint"], "matching": captured["matches"],
                   "roi_geometry": captured["geometry"]}
        matching_name = "matching-" + digest_json(detector)[:16]
        diagnosis["matching_fingerprint"] = _fixed(study.workspace, study.directory, matching_name, matches, True)[
            "artifact_fingerprint"]
        with_classification = {name: metrics.score_roc(
            captured, detector, name, None, metrics.raw_signals(None, anomaly=False)) for name in classifiers}
        with_anomaly = {name: metrics.score_roc(
            captured, detector, None, name, metrics.raw_signals(threshold, classifier=False))
            for name, threshold in anomaly_thresholds.items()}
        for classifier, anomaly in product(classifiers, anomalies):
            names = detector, classifier, anomaly
            progress("benchmark " + "/".join(names), len(entries) + 1, len(detectors) * len(classifiers) * len(anomalies))
            threshold = anomaly_thresholds[anomaly]
            stage_c = with_classification[classifier]
            stage_d1 = with_anomaly[anomaly]
            stage_d2 = metrics.score_roc(captured, *names, metrics.raw_signals(threshold))
            benchmark_name = "runtime-" + digest_json(names)[:16]
            benchmark_ref = f"{study.directory}/{benchmark_name}.json"
            if _output_path(study.workspace, benchmark_ref).exists():
                measured = read_artifact(study.workspace, benchmark_ref, "composition_runtime")
                if (measured["protocol_fingerprint"] != frozen["artifact_fingerprint"]
                        or measured.get("runtime_amendment_fingerprint") != frozen.get("runtime_amendment_fingerprint")):
                    raise EvaluationError("Runtime measurements have a different frozen protocol.")
                runtime = measured["runtime"]
            else:
                runtime = benchmark(study, names, resources, images, threshold=threshold)
                _fixed(study.workspace, study.directory, benchmark_name, {
                    "schema_version": 1, "kind": "composition_runtime", "composition": names,
                    "protocol_fingerprint": frozen["artifact_fingerprint"], "runtime": runtime,
                    "runtime_amendment_fingerprint": frozen.get("runtime_amendment_fingerprint"),
                }, True)
            entries.append({"composition": names, "C": stage_c, "D1": stage_d1,
                            "D2": stage_d2, "runtime": runtime})
    frontier = pareto(entries)
    valid = [entry for entry in entries if tuple(entry["composition"]) in frontier]
    if not valid:
        raise EvaluationError("No feasible research candidate from the frozen Selection comparison.")
    primary = min(valid, key=lambda entry: (
        -entry["D2"]["blocked_defect_recall"], -entry["D2"]["correct_type_and_localization"],
        entry["D2"]["supplier_normal_evidence_flag_rate"], entry["runtime"]["total"]["p95_ms"],
        tuple(entry["composition"]),
    ))
    low_latency = min(valid, key=lambda entry: (entry["runtime"]["total"]["p95_ms"], tuple(entry["composition"])))
    report = _fixed(study.workspace, study.directory, "selection", {
        "schema_version": 1, "kind": "composition_selection",
        "protocol_fingerprint": frozen["artifact_fingerprint"],
        "runtime_amendment_fingerprint": frozen.get("runtime_amendment_fingerprint"),
        "implementation": _code_files(["evaluation/composition_study.py"]),
        "A": {name: study.candidates[name].report["metrics"] for name in classifiers},
        "diagnostics": model_diagnostics, "cache": receipts, "compositions": entries, "pareto": frontier,
        "shortlist": {"primary": primary["composition"],
                      "low_latency_alternative": None if primary == low_latency else low_latency["composition"]},
        "calibration_candidates": [primary["composition"]],
        "research_only": True, "deployment_eligible": False,
    }, True)
    return _summary(study, report)


def _summary(study, report):
    return {"reference": f"{study.directory}/selection.json", "fingerprint": report["artifact_fingerprint"],
            "composition_count": len(report["compositions"]), "shortlist": report["shortlist"],
            "pareto_count": len(report["pareto"])}


def finalize(study, frozen, resources, progress):
    from .composition_fit import fit

    selection = read_artifact(study.workspace, f"{study.directory}/selection.json", "composition_selection")
    if (selection["protocol_fingerprint"] != frozen["artifact_fingerprint"]
            or selection.get("runtime_amendment_fingerprint") != frozen.get("runtime_amendment_fingerprint")):
        raise EvaluationError("Calibration requires a frozen Selection shortlist for this study.")
    if selection["calibration_candidates"] != [selection["shortlist"]["primary"]]:
        raise EvaluationError("Calibration candidate is inconsistent with the frozen shortlist.")
    return fit(study, selection, tuple(selection["shortlist"]["primary"]), resources, progress)
