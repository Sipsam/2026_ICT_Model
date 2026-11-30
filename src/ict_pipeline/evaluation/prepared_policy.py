"""Select reproducible operating thresholds on a separate development population."""

from collections import Counter, defaultdict

from pydantic import BaseModel, ConfigDict, Field

from ..pipeline.store import timestamp
from ..workspace import Workspace, new_run_id
from .contracts import EvaluationError
from .prepared import SCHEMA_VERSION, prediction_rows, publish, read_artifact
from .prepared_calibration import apply_calibration, calibration_population, load_calibration
from .prepared_metrics import detection_candidates, detection_matches, ratio
from .prepared_population import Role, Task, family


class Cost(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    false_positive: float = Field(default=0, ge=0)
    false_negative: float = Field(default=0, ge=0)
    review: float = Field(default=0, ge=0)
    missed_region: float = Field(default=0, ge=0)


class Requirements(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    min_defect_recall: float | None = Field(default=None, ge=0, le=1)
    max_normal_fpr: float | None = Field(default=None, ge=0, le=1)
    max_fnr: float | None = Field(default=None, ge=0, le=1)
    min_localization_recall: float | None = Field(default=None, ge=0, le=1)
    target_review_rate: float | None = Field(default=None, ge=0, le=1)
    cost: Cost | None = None


def _detection_events(report, rows, calibration):
    floor = report["score_contract"]["capture"]["score_floor"]
    iou = report["profile"]["match_iou"]
    is_defect = report["protocol"]["task"] == Task.DEFECT
    totals, events = Counter(), defaultdict(Counter)
    for row in rows:
        local = detection_candidates(row, floor, per_class=False)
        candidates = detection_candidates(row, floor)
        raw_scores = sorted({pred["score"] for pred in (*local, *candidates)})
        values = apply_calibration(calibration, raw_scores).tolist() if calibration else raw_scores
        score = dict(zip(raw_scores, values, strict=True))
        totals["regions"] += len(row["targets"])
        totals["samples"] += 1
        for pred, match in zip(local, detection_matches(row, local, iou, class_aware=False), strict=True):
            if match is not None:
                events[score[pred["score"]]]["localized"] += 1
        if is_defect:
            defect = any(gt["class_id"] != 0 for gt in row["targets"])
            totals["defect" if defect else "normal"] += 1
            detected = next((pred for pred in candidates if pred["class_id"] != 0), None)
            if detected is not None:
                event = events[score[detected["score"]]]
                event["review"] += 1
                event["tp" if defect else "fp"] += 1
        elif local:
            events[score[local[0]["score"]]]["review"] += 1
    return totals, events


def _object_events(task, rows, calibration):
    if task == Task.CLASSIFICATION:
        if calibration:
            scores = 1 - apply_calibration(calibration, [row["raw_logits"] for row in rows])[:, 0]
        else:
            scores = [1 - row["raw_class_scores"][0] for row in rows]
    else:
        scores = [row["raw_anomaly_score"] for row in rows]
        if calibration:
            scores = apply_calibration(calibration, scores)
    totals, events = Counter(samples=len(rows)), defaultdict(Counter)
    for row, score in zip(rows, scores, strict=True):
        defect = row["targets"][0]["class_id"] != 0
        totals["defect" if defect else "normal"] += 1
        event = events[float(score)]
        event["review"] += 1
        event["tp" if defect else "fp"] += 1
        if task == Task.ANOMALY and defect:
            cohort = row["cohort"]
            totals[cohort] += 1
            event[cohort] += 1
    return totals, events


def _operating_metrics(totals, counts) -> dict:
    fn = totals["defect"] - counts["tp"] if totals["defect"] else None
    missed = totals["regions"] - counts["localized"] if totals["regions"] else None
    return {
        "defect_recall": ratio(counts["tp"], totals["defect"]),
        "normal_fpr": ratio(counts["fp"], totals["normal"]),
        "fnr": ratio(fn, totals["defect"]),
        "localization_recall": ratio(counts["localized"], totals["regions"]),
        "review_rate": ratio(counts["review"], totals["samples"]),
        "known_defect_recall": ratio(counts["known_defect_evaluation"], totals["known_defect_evaluation"]),
        "other_defect_recall": ratio(counts["other_defect_evaluation"], totals["other_defect_evaluation"]),
        "false_positive": counts["fp"] if totals["normal"] else None,
        "false_negative": fn, "review": counts["review"], "missed_region": missed,
    }


def select(totals, events, requirements: Requirements) -> dict:
    limits = {
        "defect_recall": (requirements.min_defect_recall, "min"),
        "normal_fpr": (requirements.max_normal_fpr, "max"),
        "fnr": (requirements.max_fnr, "max"),
        "localization_recall": (requirements.min_localization_recall, "min"),
    }
    active = {key: (limit, bound) for key, (limit, bound) in limits.items() if limit is not None}
    cost = {key: value for key, value in requirements.cost.model_dump().items() if value} if requirements.cost else {}
    if not (active or cost or requirements.target_review_rate is not None):
        raise EvaluationError("Specify at least one operating constraint, target review rate or nonzero cost.")
    best, best_key = None, None
    counts = Counter()
    rejected = Counter()
    candidates = [None, *sorted(events, reverse=True)]
    for index, threshold in enumerate(candidates):
        if threshold is not None:
            counts.update(events[threshold])
        metrics = _operating_metrics(totals, counts)
        failures = []
        for key, (limit, bound) in active.items():
            value = metrics[key]
            if value is None:
                failures.append(f"{key}: undefined")
            elif (value < limit if bound == "min" else value > limit):
                failures.append(f"{key}: outside constraint")
        for key in cost:
            if metrics[key] is None:
                failures.append(f"{key}: undefined for cost")
        if failures:
            rejected.update(failures)
            continue
        total_cost = sum(weight * metrics[key] for key, weight in cost.items())
        target = requirements.target_review_rate
        review = metrics["review_rate"]
        key = (total_cost, abs(review - target) if target is not None else 0, review, index)
        if best_key is None or key < best_key:
            best_key = key
            best = {"threshold": threshold, "decision": "accept_none" if threshold is None else "score_gte_threshold",
                    "metrics": metrics, "cost": total_cost if cost else None}
    return {"status": "selected" if best else "infeasible", "selected": best,
            "candidates": len(candidates), "constraint_failure_counts": dict(rejected),
            "totals": dict(totals), "tie_break": "minimum cost, review-rate distance, review rate, then highest threshold"}


def load_policy(workspace: Workspace, reference: str, expected_score_contract: dict, *,
                calibration_fingerprint: str | None = None) -> dict:
    artifact = read_artifact(workspace, reference, "policy")
    if (artifact["score_contract"] != expected_score_contract or artifact["role"] != Role.POLICY
            or artifact["calibration_fingerprint"] != calibration_fingerprint):
        raise EvaluationError("Policy does not match the model, score or calibration contract.")
    return artifact


def select_policy(workspace: Workspace, evaluation: str, requirements: Requirements, output: str,
                  calibration_reference: str | None = None):
    report = read_artifact(workspace, evaluation, "evaluation")
    if (report["protocol"]["role"] != Role.POLICY or report["population"]["checkpoint_selection_overlap_groups"]):
        raise EvaluationError("Operating threshold selection requires the isolated Policy role.")
    rows = prediction_rows(workspace, report)
    task = Task(report["protocol"]["task"])
    calibration = None
    if calibration_reference:
        calibration = load_calibration(workspace, calibration_reference, report["score_contract"])
        if family(task) == "detection" and calibration["target"]["iou"] != report["profile"]["match_iou"]:
            raise EvaluationError("Detection policy and calibration matching IoU differ.")
        calibration_population(workspace, calibration, report, rows)
    if family(task) == "detection":
        totals, events = _detection_events(report, rows, calibration)
        definition = {
            "review": "image has a retained non-normal box" if task == Task.DEFECT else "image has a retained region box",
            "defect_target": "image has any annotated defect" if task == Task.DEFECT else None,
            "limitation": "Image labels and localization recall are conditional on incomplete annotations.",
            "matching": report["metrics"]["matching"],
        }
    else:
        totals, events = _object_events(task, rows, calibration)
        definition = {"review": "object score meets the threshold", "defect_target": "prepared object defect label",
                      "score": "1 - P(normal)" if task == Task.CLASSIFICATION else "higher anomaly score indicates defect"}
    result = select(totals, events, requirements)
    protocol_id = report["protocol"].get("development_protocol_identity")
    return publish(workspace, output, {
        "kind": "policy", "schema_version": SCHEMA_VERSION, "created_at": timestamp(), "id": new_run_id(),
        "source_evaluation": evaluation, "evaluation_fingerprint": report["artifact_fingerprint"],
        "dataset_identity": report["dataset_identity"], "role": Role.POLICY, "population": report["population"],
        **({"development_protocol_identity": protocol_id} if protocol_id is not None else {}),
        "model": report["model"], "score_contract": report["score_contract"], "definition": definition,
        "calibration_reference": calibration_reference,
        "calibration_fingerprint": calibration["artifact_fingerprint"] if calibration else None,
        "score_method": calibration["method"] if calibration else "raw",
        "requirements": requirements.model_dump(), "search": result, "research_only": True,
        "diagnostic_scope": "in-sample threshold search on Policy",
    }), result["status"]
