"""Fit detector-dependent calibration and research operating points."""

from collections import Counter
from math import isfinite
from time import perf_counter

import numpy as np
from scipy.special import softmax

from ..inspection.visual_config import ArtifactReference
from ..pipeline.store import RunStore
from ..workspace import atomic_write_json, digest_json
from . import composition_metrics as metrics
from .composition import FUSION, MATCHING, PROFILE, _fixed, capture, match_image
from .composition_study import benchmark, runtime_images, visual_config
from .contracts import EvaluationError
from .metrics import box_iou
from .prepared import _output_path, model_score_contract, read_artifact
from .prepared_calibration import METHODS, _binary_probability, _categorical, _fit, apply_calibration
from .prepared_policy import Cost, Requirements, _object_events, select
from .prepared_population import Role, Task, eligible, population

INPUT = "detector_generated_roi"
METHOD = {Task.REGION: "logistic", Task.CLASSIFICATION: "temperature", Task.ANOMALY: "logistic"}
FAMILY = {Task.REGION: "detection", Task.CLASSIFICATION: "classification", Task.ANOMALY: "anomaly"}
RESEARCH_POINTS = {"recall_prioritized": 0.20, "balanced": 0.10, "review_minimized": 0.05}


def score_context(config, detector, model):
    from ..inspection.visual_geometry import roi_contract

    _, capture_contract = model_score_contract(detector, config.detector.run, config.fusion.detection_raw_floor)
    return {
        "dataset_identity": config.dataset_identity,
        "development_protocol_identity": config.development_protocol_identity,
        "detector_run_sha256": detector.run_sha256,
        "detector_score_contract": capture_contract,
        "system_checkpoints": {name: ref.model_dump(include={"run", "checkpoint", "sha256"}, mode="json")
                               for name, ref in (("detection", config.detector), ("classification", config.classifier),
                                                 ("anomaly", config.anomaly))},
        "roi": roi_contract(config.fusion),
        "model_run_sha256": model.run_sha256,
        "matching": MATCHING,
    }


def _eligible(data, detector, name, task):
    if task == Task.REGION:
        rows = []
        for image in data["rows"][detector]:
            image_id = image["source_image_id"]
            for index, event in enumerate(data["matches"][image_id]):
                if event["state"] not in ("matched", "duplicate"):
                    continue
                box = event["prediction"]["box"]
                if sum(box_iou(box, target["box"]) >= PROFILE.match_iou for target in image["targets"]) != 1:
                    continue
                rows.append({"sample_id": [image_id, index], "score": event["prediction"]["score"],
                             "label": int(event["state"] == "matched")})
        return rows
    return metrics.matched_records(data, detector, name, task)


def _inputs(rows, task):
    if task == Task.REGION:
        return np.asarray([row["score"] for row in rows]), np.asarray([row["label"] for row in rows], dtype=int)
    key = "raw_logits" if task == Task.CLASSIFICATION else "raw_anomaly_score"
    return np.asarray([row[key] for row in rows]), np.asarray([row["targets"][0]["class_id"] for row in rows], dtype=int)


def _fit_one(rows, task, score, contract, common):
    scores, labels = _inputs(rows, task)
    method = METHOD[task]
    fallback = None
    try:
        parameters, objective = _fit(method, scores, labels)
    except EvaluationError as exc:
        if task != Task.REGION:
            raise
        fallback = str(exc)
        method = "raw"
        parameters, objective = _fit(method, scores, labels)
    artifact = {
        **common, "schema_version": 1, "kind": "calibration", "role": Role.CALIBRATION,
        "score_contract": score, "input_contract": INPUT, "predicted_roi": contract,
        "method": method, "parameters": parameters, "objective": objective, "fallback": fallback,
        "target": {"task": task, "definition": "conditional annotated region localization; duplicate negatives only"
                   if task == Task.REGION else "eligible unambiguous matched annotation",
                   "class_order": score["class_order"]},
        "eligible_count": len(rows), "fit_fingerprint": digest_json([scores.tolist(), labels.tolist()]),
        "label_counts": dict(Counter(map(str, labels.tolist()))), "research_only": True,
    }
    adjusted = apply_calibration(artifact, scores)
    if task == Task.CLASSIFICATION:
        before = _categorical(labels, softmax(scores, axis=1), 10)
        after = _categorical(labels, adjusted, 10)
    elif task == Task.REGION:
        before = _binary_probability(labels, scores, 10)
        after = _binary_probability(labels, adjusted, 10)
    else:
        before = {"probability_metrics": None, "ranking": metrics.metrics.ranking(labels.tolist(), scores.tolist())}
        after = _binary_probability(labels, adjusted, 10)
    return {**artifact, "diagnostics": {"before": before, "after": after}}


def _source(study, data, detector, name, selection):
    return {
        "selection_fingerprint": selection["artifact_fingerprint"], "population": data["scope"],
        "selection_created_at": selection["created_at"],
        "selection_reference": f"{study.directory}/selection.json",
        "protocol_reference": f"{study.directory}/protocol.json",
        "predictions": {family: {key: data["cache"][candidate][key] for key in ("reference", "fingerprint", "count")}
                        for family, candidate in (("detector", detector), ("scored", name))},
    }


def policy_points(data, names, calibrations):
    detector, classifier, anomaly = names
    classifiers, anomalies = data["rows"][classifier], data["rows"][anomaly]
    # Calibrate once and then replay only decisions and metrics during threshold search.
    classifier_scores, anomaly_scores = {}, {}
    for rows, target, calibration, value in (
        (classifiers, classifier_scores, calibrations[classifier], "raw_logits"),
        (anomalies, anomaly_scores, calibrations[anomaly], "raw_anomaly_score"),
    ):
        valid = [row for row in rows if row["status"] == "completed"]
        scores = apply_calibration(calibration, [row[value] for row in valid])
        scalar = 1 - scores[:, 0] if target is classifier_scores else scores
        target.update((row["sample_id"], float(score)) for row, score in zip(valid, scalar, strict=True))

    def signals(cls_threshold, anomaly_threshold):
        def signal(c, a):
            predicted = c.get("predicted_class_id") if c else None
            value = classifier_scores.get(c["sample_id"]) if c else None
            anom = anomaly_scores.get(a["sample_id"]) if a else None
            positive = value is not None and value >= cls_threshold
            return (metrics.CLASSES[predicted] if predicted and positive else None,
                    anom >= anomaly_threshold if anom is not None else None, predicted == 0 and not positive)
        return signal

    classifier_thresholds = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    anomaly_thresholds = {0.0, 0.50, 1.0}
    rows = _eligible(data, detector, anomaly, Task.ANOMALY)
    totals, events = _object_events(Task.ANOMALY, rows, calibrations[anomaly])
    for limit in (0.01, *RESEARCH_POINTS.values()):
        result = select(totals, events, Requirements(max_normal_fpr=limit, cost=Cost(false_negative=1.0)))
        if result["selected"] and result["selected"]["threshold"] is not None:
            anomaly_thresholds.add(result["selected"]["threshold"])

    # Optimize on a compact grid and retain every operating trade-off in the policy report.
    # Review-minimized uses evidence-triggered review because coverage already forces conservative image review.
    grid = []
    for c in classifier_thresholds:
        for a in sorted(anomaly_thresholds):
            report = metrics.score_roc(data, *names, signals(c, a))
            if report["blocked_defect_recall"] is None or report["supplier_normal_evidence_flag_rate"] is None:
                continue
            grid.append({"classifier": c, "anomaly": a, "metrics": report})
    points = {}
    for purpose, limit in RESEARCH_POINTS.items():
        valid = [row for row in grid if row["metrics"]["supplier_normal_evidence_flag_rate"] <= limit
                 and row["metrics"]["blocked_defect_recall"] > 0 and row["metrics"]["automatic_defect_recall"] > 0]
        chosen = min(valid, key=lambda row: (
            -row["metrics"]["blocked_defect_recall"], -row["metrics"]["correct_type_and_localization"],
            row["metrics"]["supplier_normal_evidence_flag_rate"],
            row["metrics"]["errors"].get("supplier_normal_added_anomaly_review", 0),
            -row["classifier"], -row["anomaly"],
        ), default=None)
        points[purpose] = {"status": "selected" if chosen else "infeasible", "limit": limit, "selected": chosen}
    balanced = points["balanced"]["selected"]
    ablations = None
    if balanced:
        signal = signals(balanced["classifier"], balanced["anomaly"])
        stricter = {**data, "matches": {
            key: [event for event in events if event["prediction"]["score"] >= 0.50]
            for key, events in data["matches"].items()
        }}
        ablations = {
            "C_classification_first": metrics.score_roc(data, detector, classifier, None, signal),
            "D1_anomaly_assisted_review": metrics.score_roc(data, detector, None, anomaly, signal),
            "D2_known_defect_or_anomaly_evidence": balanced["metrics"],
            "D2_stricter_raw_detector_gate_0_50": metrics.score_roc(stricter, *names, signal),
        }
    return {
        "points": points, "candidate_count": len(grid), "classifier_thresholds": classifier_thresholds,
        "anomaly_thresholds": sorted(anomaly_thresholds),
        "objective": "maximize annotated defect evidence coverage, then correct automatic types, "
                     "minimize supplier-normal evidence flags and added anomaly reviews, then higher thresholds",
        "constraints": "supplier-normal annotation evidence cap and positive automatic and blocked recall; research only",
        "balanced_ablation": ablations,
        "trade_off": [{**{k: row[k] for k in ("classifier", "anomaly")},
                       **{k: row["metrics"][k] for k in ("blocked_defect_recall", "automatic_defect_recall",
                                                        "supplier_normal_evidence_flag_rate", "review_rate")}}
                      for row in grid],
    }


def fit(study, selection, names, resources, progress):
    from ..inspection.bundle import export_bundle, load_bundle

    result_reference = f"{study.directory}/final.json"
    if _output_path(study.workspace, result_reference).exists():
        result = read_artifact(study.workspace, result_reference, "composition_final")
        if result["selection_fingerprint"] != selection["artifact_fingerprint"]:
            raise EvaluationError("Final composition has a different Selection identity.")
        return result
    detector = names[0]
    config = visual_config(study, names)
    captures = capture(study, detector, (Role.CALIBRATION,), names[1:], resources, collect=True, progress=progress)
    data = captures[Role.CALIBRATION]
    all_roi_count = sum(len(events) for events in data["matches"].values())
    calibration, pins = {}, {}
    for name in names:
        candidate = study.candidates[name]
        task = candidate.source.task
        _, score = model_score_contract(candidate.source, candidate.report["requested_run"], PROFILE.score_floor)
        context = score_context(config, study.candidates[detector].source, candidate.source)
        fit_rows = _eligible(data, detector, name, task)
        common = {**_source(study, data, detector, name, selection), "composition": list(names),
                  "eligible_predictions": all_roi_count, "excluded_predictions": all_roi_count - len(fit_rows)}
        try:
            body = _fit_one(fit_rows, task, score, context, common)
        except EvaluationError as exc:
            return _fixed(study.workspace, study.directory, "final", {
                "schema_version": 1, "kind": "composition_final", "selection_fingerprint": selection["artifact_fingerprint"],
                "status": "infeasible", "stage": "calibration", "model": name, "reason": str(exc), "population": common,
            }, True)
        artifact_name = f"calibration-{FAMILY[task]}"
        artifact = _fixed(study.workspace, study.directory, artifact_name, body, True)
        calibration[name] = artifact
        pins[name] = {"calibration": ArtifactReference(reference=f"{study.directory}/{artifact_name}.json",
                                                        sha256=artifact["artifact_fingerprint"])}
    captures = capture(study, detector, (Role.POLICY,), names[1:], resources, collect=True, progress=progress)
    policy_data = captures[Role.POLICY]
    if policy_data["scope"]["group_fingerprint"] == data["scope"]["group_fingerprint"]:
        raise EvaluationError("Reserved populations must be distinct.")
    spectrum = policy_points(policy_data, names, calibration)
    operating = _fixed(study.workspace, study.directory, "operating-points", {
        "schema_version": 1, "kind": "composition_operating_points", "selection_fingerprint": selection["artifact_fingerprint"],
        "composition": list(names), "population": policy_data["scope"], "search": spectrum,
        "calibrations": {name: artifact["artifact_fingerprint"] for name, artifact in calibration.items()},
        "research_only": True,
    }, True)
    selected = spectrum["points"]["balanced"]["selected"]
    if selected is None:
        return _fixed(study.workspace, study.directory, "final", {
            "schema_version": 1, "kind": "composition_final", "selection_fingerprint": selection["artifact_fingerprint"],
            "status": "infeasible", "stage": "policy", "operating_points_fingerprint": operating["artifact_fingerprint"],
        }, True)
    thresholds = {
        Task.REGION: float(apply_calibration(calibration[detector], [PROFILE.confidence])[0]),
        Task.CLASSIFICATION: selected["classifier"], Task.ANOMALY: selected["anomaly"],
    }
    for name in names:
        source = study.candidates[name].source
        cal = calibration[name]
        body = {
            **_source(study, policy_data, detector, name, selection), "composition": list(names), "schema_version": 1,
            "kind": "policy", "role": Role.POLICY, "input_contract": INPUT, "predicted_roi": cal["predicted_roi"],
            "score_contract": cal["score_contract"], "score_method": cal["method"],
            "calibration_fingerprint": cal["artifact_fingerprint"], "research_only": True,
            "operating_reference": f"{study.directory}/operating-points.json",
            "operating_fingerprint": operating["artifact_fingerprint"], "operating_point": "balanced",
            "search": {"status": "selected", "selected": {"threshold": thresholds[source.task],
                                                         "decision": "score_gte_threshold"}},
        }
        artifact_name = f"policy-{FAMILY[source.task]}"
        artifact = _fixed(study.workspace, study.directory, artifact_name, body, True)
        pins[name]["policy"] = ArtifactReference(reference=f"{study.directory}/{artifact_name}.json",
                                                sha256=artifact["artifact_fingerprint"])
    config = visual_config(study, names, pins)
    config_reference = f"{study.directory}/visual-config.json"
    config_path = _output_path(study.workspace, config_reference, writable=True)
    with RunStore(config_path.parent, "visual-config").lock():
        if config_path.exists():
            if config.model_validate_json(config_path.read_bytes()) != config:
                raise EvaluationError("The published visual configuration differs.")
        else:
            atomic_write_json(config_path, config.model_dump(mode="json"))
    progress("export research bundle", 0, 1)
    ref, manifest = export_bundle(study.workspace, config, resources)
    started = perf_counter()
    _, inspector = load_bundle(study.workspace, ref, resources, manifest.bundle_id)
    loading = perf_counter() - started
    measured = benchmark(study, names, resources, runtime_images(study), inspector=inspector)
    measured["verified_bundle_load_seconds"] = loading
    if measured["failed_or_partial_images"]:
        raise EvaluationError("Final integrated benchmark returned failed or partial requests.")
    return _fixed(study.workspace, study.directory, "final", {
        "schema_version": 1, "kind": "composition_final", "selection_fingerprint": selection["artifact_fingerprint"],
        "status": "completed", "candidate": list(names), "bundle": ref, "bundle_id": manifest.bundle_id,
        "visual_config": config_reference,
        "operating_points_fingerprint": operating["artifact_fingerprint"], "runtime": measured,
        "calibrations": {name: artifact["artifact_fingerprint"] for name, artifact in calibration.items()},
        "research_only": True, "deployment_eligible": False,
    }, True)
