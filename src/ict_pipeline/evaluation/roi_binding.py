"""Verify the detector, geometry and reserved cohort behind ROI score artifacts."""

from math import isfinite

from ..data.prepared_dataset import _classification_target, _cohort
from ..inspection.visual_geometry import extract_roi
from ..workspace import digest_json
from .composition import MATCHING, PROFILE, match_image
from .composition_fit import INPUT, _eligible, _inputs, score_context
from .contracts import EvaluationError
from .prepared import _base_record, read_artifact
from .prepared_calibration import load_calibration
from .prepared_policy import load_policy
from .prepared_population import Role, Task, eligible, population


def _read(workspace, reference, kind, verified_reads):
    key = (reference, kind)
    if key not in verified_reads:
        verified_reads[key] = read_artifact(workspace, reference, kind)
    return verified_reads[key]


def _cache(workspace, artifact, cat, role, score, source, detector_fingerprint, verified_reads):
    pin = artifact["predictions"][cat]
    saved = _read(workspace, pin["reference"], "composition_predictions", verified_reads)
    context = artifact["predicted_roi"]
    key = saved["key"]
    expected = {
        "dataset": artifact["predicted_roi"]["dataset_identity"],
        "protocol": artifact["predicted_roi"]["development_protocol_identity"], "role": role,
        "population": artifact["population"]["fingerprint"], "score": score, "roi": context["roi"],
        "run_sha256": source.run_sha256, "matching": MATCHING, "detector_prediction": detector_fingerprint,
    }
    rows = saved["rows"]
    if (saved["artifact_fingerprint"] != pin["fingerprint"] or saved["count"] != pin["count"]
            or saved["count"] != len(rows) or saved["created_at"] <= artifact["selection_created_at"]
            or any(digest_json(key[k]) != digest_json(v) for k, v in expected.items())):
        raise EvaluationError("Predicted ROI source cache differs from its reserved role or model contract.")
    return rows, saved["artifact_fingerprint"]


def _population(workspace, dataset, artifact, config, detector, source, expected, exposed, verified_reads=None):
    if verified_reads is None:
        verified_reads = {}
    role = Role(artifact["role"])
    context = score_context(config, detector, source)
    if (artifact["input_contract"] != INPUT or artifact["predicted_roi"] != context
            or artifact["score_contract"] != expected or not artifact["research_only"]):
        raise EvaluationError("Predicted ROI binding has a different detector, geometry or score contract.")
    selection = _read(workspace, artifact["selection_reference"], "composition_selection", verified_reads)
    frozen = _read(workspace, artifact["protocol_reference"], "composition_protocol", verified_reads)
    if (selection["artifact_fingerprint"] != artifact["selection_fingerprint"]
            or selection["protocol_fingerprint"] != frozen["artifact_fingerprint"]
            or selection["created_at"] != artifact["selection_created_at"]
            or selection["calibration_candidates"] != [artifact["composition"]]):
        raise EvaluationError("Predicted ROI artifact differs from its frozen Selection shortlist.")
    for name, reference in zip(artifact["composition"], (config.detector, config.classifier, config.anomaly), strict=True):
        score = frozen["contract"]["sources"][name]["model"]
        if score["sha256"] != reference.sha256 or score["checkpoint"] != reference.checkpoint:
            raise EvaluationError("The inspection checkpoints differ from the shortlisted composition.")
    pool, _ = eligible(dataset, Task.REGION)
    members, scope = population(pool, Task.REGION, role, set())
    groups = {row.source.group_id for row in members}
    if not members or scope != artifact["population"] or groups & exposed:
        raise EvaluationError("Predicted ROI artifact population differs or overlaps system exposure.")
    detector_rows, fingerprint = _cache(workspace, artifact, "detector", role, context["detector_score_contract"],
                                        detector, None, verified_reads)
    if len(detector_rows) != len(members):
        raise EvaluationError("Predicted ROI detector population is incomplete.")
    matches, roi_ids = {}, []
    for member, row in zip(members, detector_rows, strict=True):
        base = _base_record(dataset, member, Task.REGION, role)
        for target, sample in zip(base["targets"], member.targets, strict=True):
            target.update(classification_target=_classification_target(sample), anomaly_cohort=_cohort(sample))
        if any(row.get(key) != value for key, value in base.items()):
            raise EvaluationError("Predicted ROI detector targets differ from the reserved population.")
        image_id = member.source.image_id
        matches[image_id] = match_image(row)
        for i, event in enumerate(matches[image_id]):
            try:
                roi = extract_roi(event["prediction"]["box"], member.size, image_id, member.source.image_sha256,
                                  detector.checkpoint_record["sha256"], i, config.fusion)
            except ValueError:
                continue
            event["roi_id"] = roi.roi_id
            roi_ids.append((roi.roi_id, image_id, member.source.group_id))
    if source.task == Task.REGION:
        if artifact["predictions"]["detector"] != artifact["predictions"]["scored"]:
            raise EvaluationError("Detection calibration has a different score source.")
        scored = detector_rows
    else:
        scored, _ = _cache(workspace, artifact, "scored", role, expected, source, fingerprint, verified_reads)
        if [(row["sample_id"], row["source_image_id"], row["group_id"]) for row in scored] != roi_ids:
            raise EvaluationError("Predicted ROI score cache covers a different crop population.")
    return groups, {"matches": matches, "rows": {"detector": detector_rows, "scored": scored}}


def verify_link(workspace, config, reference, source, detector, dataset, exposed, expected, verified_reads):
    from ..inspection.visual_artifacts import ScorePolicy

    if reference.calibration is None:
        raise EvaluationError("Predicted ROI policy requires a compatible calibration.")
    calibration = load_calibration(workspace, reference.calibration.reference, expected)
    if calibration["artifact_fingerprint"] != reference.calibration.sha256:
        raise EvaluationError("Predicted ROI calibration fingerprint differs.")
    cal_groups, data = _population(workspace, dataset, calibration, config, detector, source, expected, exposed,
                                   verified_reads)
    clean = _eligible(data, "detector", "scored", source.task)
    scores, labels = _inputs(clean, source.task)
    method, parameters = calibration["method"], calibration["parameters"]
    if (len(clean) != calibration["eligible_count"]
            or digest_json([scores.tolist(), labels.tolist()]) != calibration["fit_fingerprint"]):
        raise EvaluationError("Predicted ROI calibration input and target membership differs.")
    if method == "temperature" and not (isfinite(parameters["temperature"]) and parameters["temperature"] > 0):
        raise EvaluationError("Invalid predicted ROI temperature.")
    if method == "logistic" and (
        parameters["slope"] < 0 or parameters["scale"] <= 0
        or not all(isfinite(parameters[key]) for key in ("slope", "intercept", "scale", "center"))
    ):
        raise EvaluationError("Invalid predicted ROI logistic calibration.")
    policy, policy_groups = None, set()
    if reference.policy is not None:
        policy = load_policy(workspace, reference.policy.reference, expected,
                             calibration_fingerprint=calibration["artifact_fingerprint"])
        if (reference.policy.sha256 != policy["artifact_fingerprint"] or policy["score_method"] != method
                or policy["selection_fingerprint"] != calibration["selection_fingerprint"]
                or policy["composition"] != calibration["composition"]):
            raise EvaluationError("Predicted ROI policy calibration or Selection linkage differs.")
        policy_groups, _ = _population(workspace, dataset, policy, config, detector, source, expected,
                                       exposed | cal_groups, verified_reads)
        point = _read(workspace, policy["operating_reference"], "composition_operating_points", verified_reads)
        chosen = point["search"]["points"][policy["operating_point"]]
        candidate = policy["composition"][(Task.REGION, Task.CLASSIFICATION, Task.ANOMALY).index(source.task)]
        if (policy["operating_fingerprint"] != point["artifact_fingerprint"]
                or policy["selection_fingerprint"] != point["selection_fingerprint"]
                or policy["population"] != point["population"] or chosen["status"] != "selected"
                or point["calibrations"][candidate] != calibration["artifact_fingerprint"]):
            raise EvaluationError("Predicted ROI joint operating point differs or is infeasible.")
        selected = policy["search"]["selected"]
        threshold = selected["threshold"]
        if source.task == Task.REGION:
            from .prepared_calibration import apply_calibration

            checked = float(apply_calibration(calibration, [PROFILE.confidence])[0])
        else:
            checked = chosen["selected"]["classifier" if source.task == Task.CLASSIFICATION else "anomaly"]
        if (policy["search"]["status"] != "selected" or selected["decision"] != "score_gte_threshold"
                or not 0 <= threshold <= 1 or threshold != checked):
            raise EvaluationError("Predicted ROI threshold differs from its verified operating point.")
    return ScorePolicy(calibration, policy, predicted_roi=True), cal_groups, policy_groups
