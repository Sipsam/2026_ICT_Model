"""Fit and apply development-only calibration using verified prediction records."""

from math import isfinite

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, softmax

from ..pipeline.store import timestamp
from ..workspace import Workspace, new_run_id
from .contracts import EvaluationError
from .prepared import SCHEMA_VERSION, prediction_rows, publish, read_artifact, source_evaluation
from .prepared_metrics import detection_candidates, detection_matches, distribution, ranking
from .prepared_population import Role, Task, family

METHODS = {
    "classification": ("temperature",),
    "detection": ("raw", "logistic"),
    "anomaly": ("raw", "logistic", "normal-quantile"),
}


def load_calibration(workspace: Workspace, reference: str, expected_score_contract: dict) -> dict:
    artifact = read_artifact(workspace, reference, "calibration")
    if (artifact["score_contract"] != expected_score_contract or artifact["role"] != Role.CALIBRATION
            or artifact["method"] not in METHODS[expected_score_contract["model"]["family"]]):
        raise EvaluationError("Calibration model, checkpoint, task, class order or score contract differs.")
    return artifact


def apply_calibration(artifact: dict, values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise EvaluationError("Calibration requires finite input scores.")
    method, parameters = artifact["method"], artifact["parameters"]
    if method == "temperature":
        if values.ndim != 2 or values.shape[1] != len(artifact["score_contract"]["class_order"]):
            raise EvaluationError("Temperature scaling requires logits in the verified class order.")
        return softmax(values / parameters["temperature"], axis=1)
    if values.ndim != 1:
        raise EvaluationError("Calibration requires scalar scores.")
    if method == "logistic":
        return expit(parameters["slope"] * ((values - parameters["center"]) / parameters["scale"])
                     + parameters["intercept"])
    if method == "normal-quantile":
        reference = parameters["sorted_normal_scores"]
        return np.searchsorted(reference, values, side="right") / len(reference)
    if method == "raw":
        return values
    raise EvaluationError("Unknown calibration method.")


def _inputs(report: dict, rows: list[dict]):
    task = Task(report["protocol"]["task"])
    if task == Task.CLASSIFICATION:
        return (np.asarray([row["raw_logits"] for row in rows], dtype=np.float64),
                np.asarray([row["targets"][0]["class_id"] for row in rows], dtype=int))
    if task == Task.ANOMALY:
        return (np.asarray([row["raw_anomaly_score"] for row in rows], dtype=np.float64),
                np.asarray([row["targets"][0]["class_id"] for row in rows], dtype=int))
    scores, labels = [], []
    floor = report["score_contract"]["capture"]["score_floor"]
    iou = report["profile"]["match_iou"]
    for row in rows:
        candidates = detection_candidates(row, floor)
        matches = detection_matches(row, candidates, iou, class_aware=True)
        scores.extend(pred["score"] for pred in candidates)
        labels.extend(match is not None for match in matches)
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=int)


def reliability(confidence, correct, bins: int) -> tuple[float, list[dict]]:
    bucket = np.minimum((np.asarray(confidence) * bins).astype(int), bins - 1)
    values = []
    gap = 0.0
    for index in range(bins):
        mask = bucket == index
        count = int(mask.sum())
        avg = float(np.mean(confidence[mask])) if count else None
        rate = float(np.mean(correct[mask])) if count else None
        if count:
            gap += count * abs(avg - rate)
        values.append({"lower": index / bins, "upper": (index + 1) / bins, "count": count,
                       "mean_score": avg, "observed_rate": rate})
    return gap / len(confidence), values


def _binary_probability(labels, p, bins) -> dict:
    epsilon = np.finfo(np.float64).eps
    p_clipped = np.clip(p, epsilon, 1 - epsilon)
    nll = -np.mean(np.where(labels, np.log(p_clipped), np.log1p(-p_clipped)))
    ece, values = reliability(p, labels, bins)
    return {"negative_log_likelihood": float(nll), "binary_brier": float(np.mean((p - labels) ** 2)),
            "ece": ece, "reliability": values}


def _categorical(labels, p, bins) -> dict:
    expected = np.eye(p.shape[1])[labels]
    guesses = p.argmax(axis=1)
    ece, values = reliability(p.max(axis=1), guesses == labels, bins)
    return {"negative_log_likelihood": float(-np.log(np.maximum(
        p[np.arange(len(labels)), labels], np.finfo(np.float64).tiny)).mean()),
        "multiclass_brier": float(np.sum((p - expected) ** 2, axis=1).mean()),
        "top_label_ece": ece, "top_label_reliability": values,
        "binary_defect": _binary_probability(labels != 0, 1 - p[:, 0], bins)}


def _fit(method, scores, labels) -> tuple[dict, str]:
    if not len(scores):
        raise EvaluationError("Calibration has no eligible scored predictions.")
    if method == "raw":
        return {}, "identity"
    if method == "normal-quantile":
        normal = sorted(scores[labels == 0].tolist())
        if not normal:
            raise EvaluationError("Normal-reference quantile requires normal reference scores.")
        return {"sorted_normal_scores": normal}, "right-continuous empirical CDF of supplier research normals"
    if len(set(labels)) < 2:
        raise EvaluationError("Calibration fitting requires at least two distinct target labels.")
    if method == "temperature":
        if not np.any(np.ptp(scores, axis=1)):
            raise EvaluationError("Temperature is unidentifiable from constant per-sample logits.")

        def objective(log_temperature):
            values = scores / np.exp(log_temperature)
            return float(np.mean(logsumexp(values, axis=1) - values[np.arange(len(labels)), labels]))

        result = minimize_scalar(objective, bounds=(-5, 5), method="bounded", options={"xatol": 1e-8})
        if not result.success or not isfinite(result.fun):
            raise EvaluationError("Temperature optimization failed.")
        fitted = min((0.0, float(result.x), -5.0, 5.0), key=objective)
        return {"temperature": float(np.exp(fitted)), "log_temperature_bounds": [-5.0, 5.0]}, "mean multiclass NLL"

    center, scale = float(np.mean(scores)), float(np.std(scores))
    if not isfinite(scale) or scale <= 0:
        raise EvaluationError("Logistic calibration requires varying finite scores.")
    x = (scores - center) / scale
    ridge = 1e-4

    def objective(params):
        slope, intercept = params
        z = slope * x + intercept
        residual = expit(z) - labels
        return (float(np.mean(np.logaddexp(0, z) - labels * z) + ridge * slope ** 2 / 2),
                np.array([np.mean(residual * x) + ridge * slope, np.mean(residual)]))

    result = minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(0, None), (None, None)])
    if not result.success or not np.isfinite(result.x).all():
        raise EvaluationError("Logistic calibration optimization failed.")
    slope, intercept = result.x.tolist()
    return {"slope": slope, "intercept": intercept, "center": center, "scale": scale, "ridge": ridge}, (
        "mean binary NLL plus half ridge times standardized nonnegative slope squared"
    )


def _diagnostics(report, rows, artifact, bins):
    scores, labels = _inputs(report, rows)
    if not len(scores):
        return {"undefined": "no scored predictions"}
    method = artifact["method"]
    adjusted = apply_calibration(artifact, scores)
    if method == "temperature":
        return {"before": _categorical(labels, softmax(scores, axis=1), bins),
                "after": _categorical(labels, adjusted, bins), "target_count": len(labels)}
    detection = report["model"]["family"] == "detection"
    before = {"ranking": ranking(labels.tolist(), scores)}
    after = {"ranking": ranking(labels.tolist(), adjusted)}
    if detection:
        before["box_confidence_diagnostics"] = _binary_probability(labels, scores, bins)
    if method == "logistic":
        after["calibrated_target_probability"] = _binary_probability(labels, adjusted, bins)
    elif method == "normal-quantile":
        after["normal_reference_percentile"] = distribution(adjusted)
    elif detection:
        after = before
    return {"before": before, "after": after, "target_count": len(labels),
            "positive_targets": int(sum(labels)), "raw_score_range_observed": [float(min(scores)), float(max(scores))]}


def _disjoint(left, right) -> None:
    for key in ("group_id", "source_image_id"):
        if {row[key] for row in left} & {row[key] for row in right}:
            raise EvaluationError("Calibration and downstream development populations overlap by group or source image.")


def calibration_target(report: dict, method: str) -> dict:
    task = Task(report["protocol"]["task"])
    if task == Task.CLASSIFICATION:
        return {"label": "six-class closed-set class; binary probability is 1 - P(normal)"}
    if task == Task.ANOMALY:
        return {"label": "supplier-research normal versus known and other defects",
                "cohorts": report["population"]["cohorts"], "verified_normal": False,
                "score_output": "normal reference percentile" if method == "normal-quantile" else
                "research-label probability" if method == "logistic" else "native score"}
    return {"label": "retained box matched to a same-class annotation at the fixed IoU, one box per GT",
            "iou": report["profile"]["match_iou"], "candidate_cap": report["metrics"]["matching"],
            "limitations": "Partial background annotations. Missed GT and image-level defect probability are outside this target."}


def calibrate(workspace: Workspace, evaluation: str, method: str, output: str, *, bins: int = 10,
              diagnostic: str | None = None):
    report = read_artifact(workspace, evaluation, "evaluation")
    rows = prediction_rows(workspace, report)
    task = Task(report["protocol"]["task"])
    if (report["protocol"]["role"] != Role.CALIBRATION or report["population"]["checkpoint_selection_overlap_groups"]
            or not 2 <= bins <= 100):
        raise EvaluationError("Calibration fitting requires the isolated Calibration role and 2–100 reliability bins.")
    if method not in METHODS[family(task)]:
        raise EvaluationError("This calibration method is unavailable for the task.")
    if family(task) == "detection" and report["score_contract"]["score"] != (
        "backend per-box confidence in [0,1] after native candidate filtering"
    ):
        raise EvaluationError("Detection calibration requires a verified backend per-box score contract.")
    scores, labels = _inputs(report, rows)
    parameters, objective = _fit(method, scores, labels)
    target = calibration_target(report, method)
    body = {
        "schema_version": SCHEMA_VERSION, "kind": "calibration", "id": new_run_id(), "created_at": timestamp(),
        "source_evaluation": evaluation, "evaluation_fingerprint": report["artifact_fingerprint"],
        "dataset_identity": report["dataset_identity"], "role": Role.CALIBRATION,
        "population": report["population"], "model": report["model"], "score_contract": report["score_contract"],
        "method": method, "parameters": parameters, "objective": objective, "target": target,
        "reliability": {"bins": bins, "scheme": "equal width, [lower, upper), last bin includes 1",
                        "ece": "count-weighted absolute mean score minus observed frequency per bin"},
        "research_only": True,
    }
    protocol_id = report["protocol"].get("development_protocol_identity")
    if protocol_id is not None:
        body["development_protocol_identity"] = protocol_id
    body["fit_diagnostics"] = {"scope": "in-sample", **_diagnostics(report, rows, body, bins)}
    if diagnostic:
        other = read_artifact(workspace, diagnostic, "evaluation")
        role = other["protocol"]["role"]
        if (role not in (Role.SELECTION, Role.POLICY) or other["dataset_identity"] != report["dataset_identity"]
                or other["score_contract"] != report["score_contract"]
                or other["protocol"].get("development_protocol_identity") != protocol_id
                or (family(task) == "detection" and other["profile"]["match_iou"] != target["iou"])):
            raise EvaluationError("Calibration diagnostics require a compatible distinct Selection or Policy evaluation.")
        other_rows = prediction_rows(workspace, other)
        _disjoint(rows, other_rows)
        body["development_diagnostics"] = {"evaluation": diagnostic, "role": role,
                                           "fingerprint": other["artifact_fingerprint"],
                                           **_diagnostics(other, other_rows, body, bins)}
    return publish(workspace, output, body)


def calibration_population(workspace: Workspace, artifact: dict, report: dict, rows: list[dict]) -> None:
    fit = source_evaluation(workspace, artifact)
    if fit["dataset_identity"] != report["dataset_identity"] or fit["population"]["checkpoint_selection_overlap_groups"]:
        raise EvaluationError("Calibration fit population identity or role differs.")
    if fit["protocol"].get("development_protocol_identity") != report["protocol"].get("development_protocol_identity"):
        raise EvaluationError("Calibration and Policy Development Protocol identities differ.")
    _disjoint(prediction_rows(workspace, fit), rows)
