"""Inspection metrics with explicit annotation and decision denominators."""

from collections import Counter, defaultdict
from math import isfinite

from ..inspection.visual import aggregate, decide
from . import prepared_metrics as metrics
from .metrics import box_iou
from .prepared_population import ANOMALY_COHORTS, Task, class_order

CLASSES = class_order(Task.CLASSIFICATION)


def target_cohort(target):
    return target["anomaly_cohort"]


def evidence(data, detector, classifier=None, anomaly=None):
    classifications = {row["sample_id"]: row for row in data["rows"].get(classifier, ())}
    anomalies = {row["sample_id"]: row for row in data["rows"].get(anomaly, ())}
    for image in data["rows"][detector]:
        events = data["matches"][image["source_image_id"]]
        yield image, [
            (event, classifications.get(event.get("roi_id")), anomalies.get(event.get("roi_id"))) for event in events
        ]


def matched_records(data, detector, model, task):
    result = []
    key = "raw_logits" if task == Task.CLASSIFICATION else "raw_anomaly_score"
    for image, events in evidence(data, detector, model if task == Task.CLASSIFICATION else None,
                                  model if task == Task.ANOMALY else None):
        for event, c, a in events:
            row = c if task == Task.CLASSIFICATION else a
            if event["state"] != "matched" or not row or key not in row:
                continue
            target = image["targets"][event["target"]]
            cohort = target_cohort(target)
            label = 0 if cohort == ANOMALY_COHORTS[0] else 1
            if task == Task.CLASSIFICATION:
                label = target["classification_target"]
                if label is None:
                    continue
            result.append({**row, "cohort": cohort, "targets": [{**target, "class_id": label}]})
    return result


def paired(predicted, historical, task):
    gt = {row["object_id"]: row for row in historical}
    # Classification eligibility can be narrower than supplier-normal anomaly eligibility.
    pred = [row for row in predicted if row["targets"][0]["object_id"] in gt]
    gt = [gt[row["targets"][0]["object_id"]] for row in pred]
    score = metrics.classification if task == Task.CLASSIFICATION else lambda rows: metrics.anomaly(rows, None)
    result = {"paired_count": len(gt), "gt_roi": score(gt), "predicted_roi": score(pred)}
    if task == Task.ANOMALY:
        result["predicted_minus_gt"] = {
            cohort: metrics.distribution(a["raw_anomaly_score"] - b["raw_anomaly_score"]
                                         for a, b in zip(pred, gt, strict=True) if a["cohort"] == cohort)
            for cohort in ANOMALY_COHORTS
        }
    return result


def localization(data, detector, profile):
    rows = data["rows"][detector]
    successful = [row for row in rows if row["status"] == "completed"]
    counts = Counter(detection_failed_images=len(rows) - len(successful))
    hits, totals = Counter(), Counter()
    for row in rows:
        matched = set()
        for event in data["matches"][row["source_image_id"]]:
            counts[event["state"]] += 1
            if event["target"] is not None:
                matched.add(event["target"])
            if event.get("roi_failure"):
                counts["invalid_roi"] += 1
        counts["roi_count"] += len(data["geometry"][row["source_image_id"]])
        counts["collected_predictions"] += len(row.get("detections", []))
        for i, target in enumerate(row["targets"]):
            categories = [target_cohort(target), "all"]
            x0, y0, x1, y1 = target["box"]
            if min(x1 - x0, y1 - y0) < 128:
                categories.append("small")
            totals.update(categories)
            if i in matched:
                hits.update(categories)
    # Failed images contribute missed targets to both AP and localization recall.
    all_rows = [row if row["status"] == "completed" else {
        **row, "detections": [], "coordinate_metadata": {"input_size": row["original_size"], "resize": "stretch"},
    } for row in rows]
    return {**metrics.detection(all_rows, Task.REGION, profile), **dict(counts), "by_cohort": {
        name: {"total": count, "localized": hits[name], "missed": count - hits[name],
               "recall": metrics.ratio(hits[name], count)} for name, count in totals.items()}}


def diagnostic_threshold(records, normal_fpr):
    from .prepared_policy import Cost, Requirements, _object_events, select

    totals, events = _object_events(Task.ANOMALY, records, None)
    return select(totals, events, Requirements(max_normal_fpr=normal_fpr, cost=Cost(false_negative=1.0)))


def score_roc(data, detector, classifier, anomaly, signals):
    counts, denominators, errors = Counter(), Counter(), Counter()
    images = Counter()
    examples = []
    for image, events in evidence(data, detector, classifier, anomaly):
        matched = {}
        objects = []
        failures = [{"stage": "detection"}] if image["status"] != "completed" else []
        for event, cls, ano in events:
            result = signals(cls, ano)
            label, high, classifier_normal = result
            failed = bool(event.get("roi_failure") or (classifier and (not cls or cls["status"] != "completed"))
                          or (anomaly and (not ano or ano["status"] != "completed")))
            if failed:
                failures.append({"stage": "roi"})
                counts["roi_inference_failed"] += 1
            decision = decide(detector=None, classification=label, anomaly=high, failures=failed,
                              missing=["coverage_unverified"], conflict_policy="review_required",
                              policies={}, classifier_normal=classifier_normal)
            objects.append({"classification": cls, "anomaly": ano, "decision": decision})
            counts[decision["state"]] += 1
            errors["conflicting_evidence"] += bool(decision["conflicting_evidence"])
            if event["state"] in ("duplicate", "ambiguous", "unmatched"):
                errors[event["state"]] += 1
            if event["target"] is not None:
                matched[event["target"]] = (event, decision, classifier_normal, high, failed)
            elif decision["state"] == "defective":
                counts["unmatched_defect_decisions"] += 1
        has_defect = False
        for index, target in enumerate(image["targets"]):
            cohort = target_cohort(target)
            denominators[cohort] += 1
            defect = cohort != ANOMALY_COHORTS[0]
            has_defect |= defect
            row = matched.get(index)
            if row is None:
                if defect:
                    errors["detector_miss"] += 1
                    max_iou = max((box_iou(target["box"], pred["box"]) for pred in image.get("detections", [])
                                   if pred["score"] >= 0.25), default=0)
                    errors["poor_localization"] += 0 < max_iou < 0.5
                    if len(examples) < 20:
                        examples.append({"image_id": image["source_image_id"], "object_id": target["object_id"],
                                         "error": "detector_miss", "best_iou": max_iou})
                continue
            event, decision, cls_normal, high, failed = row
            automatic = decision["state"] == "defective"
            blocked = automatic or decision["unknown_anomaly"]
            counts[(cohort, "auto")] += automatic
            counts[(cohort, "blocked")] += blocked
            counts[(cohort, "review")] += decision["state"] == "review_required"
            counts["research_normal_candidate"] += bool(cls_normal and high is False and not failed)
            if defect:
                errors["classifier_false_normal"] += bool(classifier and cls_normal)
                errors["anomaly_false_negative"] += bool(anomaly and high is False)
                errors["roi_failure_on_defect"] += failed
                errors["anomaly_assisted_defect_recovery"] += bool(classifier and anomaly and not automatic and high)
                errors["classifier_normal_recovered_by_anomaly"] += bool(cls_normal and high)
                if cohort == ANOMALY_COHORTS[1] and automatic:
                    label = target["classification_target"]
                    correct = label is not None and decision["defect_type"] == CLASSES[label]
                    counts["correct_defect_type"] += correct
                    errors["incorrect_defect_type"] += not correct
                if not blocked and len(examples) < 20:
                    examples.append({"image_id": image["source_image_id"], "object_id": target["object_id"],
                                     "roi_id": event.get("roi_id"), "error": "no_defect_evidence"})
            else:
                errors["high_scoring_supplier_normal"] += bool(high)
                errors["supplier_normal_added_anomaly_review"] += bool(classifier and anomaly and not automatic and high)
        image_state, _ = aggregate(objects, failures, "unknown", "unknown", "unknown",
                                   detector_completed=image["status"] == "completed")
        images[image_state] += 1
        images["annotated_defect_images" if has_defect else "supplier_normal_annotations_only"] += 1
        if has_defect:
            images["annotated_defect_automatic_hits"] += image_state == "defective"
            images["annotated_defect_images_with_anomaly_evidence"] += any(
                obj["decision"]["unknown_anomaly"] for obj in objects)
            images["annotated_defect_image_escapes"] += image_state == "normal"
    normal, known, other = ANOMALY_COHORTS
    defects = denominators[known] + denominators[other]
    auto = counts[known, "auto"] + counts[other, "auto"]
    blocked = counts[known, "blocked"] + counts[other, "blocked"]
    total_predictions = sum(counts[key] for key in ("defective", "review_required", "inference_failed", "normal"))
    return {
        "automatic_defect_recall": metrics.ratio(auto, defects),
        "blocked_defect_recall": metrics.ratio(blocked, defects),
        "automatic_defect_fnr": metrics.ratio(defects - auto, defects),
        "missed_defect_regions": defects - auto, "defect_regions_without_positive_evidence": defects - blocked,
        "known_defect_recall": metrics.ratio(counts[known, "auto"], denominators[known]),
        "other_defect_recall": metrics.ratio(counts[other, "auto"], denominators[other]),
        "known_defect_blocked_recall": metrics.ratio(counts[known, "blocked"], denominators[known]),
        "other_defect_blocked_recall": metrics.ratio(counts[other, "blocked"], denominators[other]),
        "correct_type_and_localization": counts["correct_defect_type"],
        "supplier_normal_fpr": metrics.ratio(counts[normal, "auto"], denominators[normal]),
        "supplier_normal_evidence_flag_rate": metrics.ratio(counts[normal, "blocked"], denominators[normal]),
        "false_defect_count": counts[normal, "auto"],
        "automatic_decision_coverage": metrics.ratio(counts["defective"], total_predictions),
        "automatic_normal_candidate_coverage": metrics.ratio(counts["research_normal_candidate"], total_predictions),
        "review_rate": metrics.ratio(counts["review_required"], total_predictions),
        "inference_failure_count": counts["roi_inference_failed"],
        "unknown_background_defect_decisions": counts["unmatched_defect_decisions"],
        "cohorts": {key: {"total": value, "automatic": counts[key, "auto"], "blocked": counts[key, "blocked"],
                          "review": counts[key, "review"]} for key, value in denominators.items()},
        "errors": dict(errors),
        "error_policy": "Error categories overlap. A conservative review without positive model evidence is reported separately.",
        "examples": examples,
        "image": {**dict(images),
                  "annotated_defect_image_recall": metrics.ratio(images["annotated_defect_automatic_hits"],
                                                                 images["annotated_defect_images"]),
                  "automatic_decision_coverage": metrics.ratio(images["defective"], images["annotated_defect_images"]
                                                                + images["supplier_normal_annotations_only"]),
                  "specificity": None, "specificity_undefined": "Complete image normal condition is unverified."},
    }


def raw_signals(threshold, *, classifier=True, anomaly=True):
    def signals(c, a):
        predicted = c.get("predicted_class_id") if classifier and c else None
        score = a.get("raw_anomaly_score") if anomaly and a else None
        high = score >= threshold if score is not None and threshold is not None and isfinite(threshold) else None
        return CLASSES[predicted] if predicted else None, high, predicted == 0
    return signals
