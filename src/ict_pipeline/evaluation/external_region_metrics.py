"""Score a partially annotated original-image population without imputing background truth."""

from collections import Counter, defaultdict

import numpy as np

from .composition import match_image
from .contracts import EvaluationError
from .external_crop_metrics import _rates, _scores, _types
from .metrics import box_iou
from .prepared_calibration import _binary_probability
from .prepared_metrics import distribution, ratio

DEFECTS = {"misalignment", "other_defect"}


def _events(sample, record):
    targets = [target for target in sample["targets"] if target["target"] != "spike"]
    objects = {obj["roi"]["candidate_index"]: obj for obj in record["objects"]}
    detections = [
        {"box": obj["roi"]["validated_box"], "score": obj["detector"]["raw_score"], "class_id": 0, "index": key}
        for key, obj in objects.items()
    ]
    events = match_image({"status": "completed", "targets": targets, "detections": detections})
    return targets, [(event, objects[event["prediction"]["index"]]) for event in events]


def inspect_matches(sample, record):
    targets, events = _events(sample, record)
    matched = {event["target"]: obj for event, obj in events if event["target"] is not None}
    return [(targets[index], obj) for index, obj in matched.items()], [
        target for index, target in enumerate(targets) if index not in matched]


def _rate(numerator, denominator):
    return {"numerator": int(numerator), "denominator": int(denominator), "rate": ratio(numerator, denominator)}


def _image(sample, record):
    totals = Counter()
    scores, localization_scores = [], []
    image_defect = any(row["target"] in DEFECTS | {"spike"} for row in sample["targets"])
    state = record["state"]
    totals.update(images=1, annotated_defect_images=image_defect,
                  annotated_defect_automatic_images=image_defect and state == "defective",
                  annotated_defect_images_without_positive_evidence=image_defect and state != "defective"
                  and not any(obj["decision"]["unknown_anomaly"] for obj in record["objects"]),
                  image_review=state == "review_required", image_automatic=state in ("defective", "normal"),
                  actual_normal_images=state == "normal", automatic_defective_images=state == "defective",
                  image_inference_failed=state == "inference_failed", image_incomplete=record["execution"] != "complete",
                  research_normal_candidate_images=record["research_normal_candidate"],
                  spike_polygons=sum(row["target"] == "spike" for row in sample["targets"]))
    targets, events = _events(sample, record)
    matched = {event["target"]: (event, obj) for event, obj in events if event["target"] is not None}
    by_size = defaultdict(Counter)
    for index, target in enumerate(targets):
        label = target["target"]
        defect = label in DEFECTS
        name = "known" if label == "misalignment" else "other" if label == "other_defect" else label
        event, obj = matched.get(index, (None, None))
        localized = obj is not None
        decision = obj["decision"] if localized else {}
        auto = decision.get("state") == "defective"
        anomaly_backed = bool(decision.get("unknown_anomaly"))
        short_side = min(target["box"][2] - target["box"][0], target["box"][3] - target["box"][1])
        scale = "<128" if short_side < 128 else "128-255" if short_side < 256 else ">=256"
        by_size[scale].update(regions=1, localized=localized, defects=defect,
                             automatic_defects=defect and auto, intercepted_defects=defect and (auto or anomaly_backed),
                             known_defects=name == "known", correctly_typed=name == "known" and auto
                             and decision.get("defect_type") == label,
                             anomaly_positive_defects=defect and bool(obj and obj.get("anomaly")
                                                                    and obj["anomaly"]["anomaly_signal"]),
                             matched_reviews=decision.get("state") == "review_required")
        totals.update(regions=1, localized=localized, missed_regions=not localized,
                      localized_and_calibrated=localized and obj["detector"]["localization_signal"] is True,
                      defects=defect, automatic_defects=defect and auto, intercepted_defects=defect and (auto or anomaly_backed),
                      defects_without_evidence=defect and not (auto or anomaly_backed),
                      detector_missed_defects=defect and not localized,
                      poorly_localized_defects=defect and not localized and any(
                          0 < box_iou(target["box"], candidate["roi"]["validated_box"]) < 0.5
                          for candidate in record["objects"]),
                      localized_without_automatic_defect=defect and localized and not auto,
                      anomaly_assisted_review=defect and not auto and anomaly_backed,
                      defect_type_errors=defect and auto and decision.get("defect_type") != label,
                      correctly_typed=name == "known" and auto and decision.get("defect_type") == label,
                      actual_normal_defect_regions=defect and decision.get("state") == "normal")
        totals.update({f"total_{name}": 1, f"localized_{name}": int(localized), f"auto_{name}": int(auto),
                       f"intercepted_{name}": int(auto or anomaly_backed)})
        if localized and label != "unknown" and event["state"] == "matched":
            classifier, anomaly = obj["classification"] or {}, obj["anomaly"] or {}
            scores.append({
                "target": label, "group": sample["group"], "guess": classifier.get("predicted_class"),
                "classifier_signal": classifier.get("defect_signal"), "anomaly_signal": anomaly.get("anomaly_signal"),
                "anomaly_raw": anomaly.get("raw_score"), "anomaly_calibrated": anomaly.get("calibrated_score"),
                "class_raw": classifier.get("class_scores"), "class_calibrated": classifier.get("calibrated_class_scores"),
            })
    for event, obj in events:
        status = event["state"]
        decision = obj["decision"]
        name = "roi_" + decision["state"]
        totals.update({"roi_events": 1, name: 1, "match_" + status: 1,
                       "unknown_background_defect_events": int(status == "unmatched" and decision["state"] == "defective"),
                       "roi_research_normal_candidates": int(obj["research_normal_candidate"])})
        if status in ("matched", "duplicate") and obj["detector"]["calibrated_score"] is not None:
            localization_scores.append((status == "matched", obj["detector"]["raw_score"],
                                        obj["detector"]["calibrated_score"]))
    return totals, by_size, scores, localization_scores


OPERATING_METRICS = {
    "localization_recall": ("localized", "regions"),
    "localization_policy_recall": ("localized_and_calibrated", "regions"),
    "known_region_localization_recall": ("localized_known", "total_known"),
    "other_region_localization_recall": ("localized_other", "total_other"),
    "automatic_defect_recall": ("automatic_defects", "defects"),
    "evidence_interception": ("intercepted_defects", "defects"),
    "known_automatic_defect_recall": ("auto_known", "total_known"),
    "other_automatic_defect_recall": ("auto_other", "total_other"),
    "correct_type_recall": ("correctly_typed", "total_known"),
    "supplier_normal_region_fpr": ("auto_normal", "total_normal"),
    "roi_review_rate": ("roi_review_required", "roi_events"),
    "image_review_rate": ("image_review", "images"),
    "image_automatic_coverage": ("image_automatic", "images"),
    "annotated_defect_image_recall": ("annotated_defect_automatic_images", "annotated_defect_images"),
}


def _operating(counts):
    return {key: _rate(counts[num], counts[den]) for key, (num, den) in OPERATING_METRICS.items()}


def _intervals(groups):
    samples = list(groups.values())
    if len(samples) < 2:
        return {}
    rng = np.random.default_rng(71900)
    values = defaultdict(list)
    for _ in range(500):
        counts = sum((samples[index] for index in rng.integers(len(samples), size=len(samples))), Counter())
        for key, result in _operating(counts).items():
            if result["rate"] is not None:
                values[key].append(result["rate"])
    return {key: {"interval": np.quantile(scores, (0.025, 0.975)).tolist(), "defined_replicates": len(scores)}
            for key, scores in values.items() if len(scores) > 1}


def summarize(population, predictions):
    if [row["id"] for row in population] != [row["id"] for row in predictions]:
        raise EvaluationError("Original-image predictions must cover the frozen population in order.")
    total, groups, sizes, domains = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    scores, localization_scores = [], []
    for sample, result in zip(population, predictions, strict=True):
        counts, scale, components, localization = _image(sample, result["record"])
        total.update(counts)
        groups[sample["group"]].update(counts)
        for dimension in ("domain", "board", "component", "capture_date"):
            domains[f"{dimension}/{sample[dimension]}"].update(counts)
        for key, value in scale.items():
            sizes[key].update(value)
        scores.extend(components)
        localization_scores.extend(localization)
    probability, _ = _scores(scores)
    if localization_scores:
        labels, raw, calibrated = (np.asarray(values) for values in zip(*localization_scores, strict=True))
        localization = {"matched": int(labels.sum()), "duplicate_negatives": len(labels) - int(labels.sum()),
                        "raw": _binary_probability(labels, raw, 10),
                        "calibrated": _binary_probability(labels, calibrated, 10)}
    else:
        localization = None
    return {
        "counts": dict(total), "geometric_groups": len(groups), "rates": _operating(total), "intervals": _intervals(groups),
        "by_domain": {key: {"images": counts["images"], "rates": _operating(counts)}
                      for key, counts in sorted(domains.items())},
        "by_region_short_side_px": {
            key: {"counts": {name: int(count) for name, count in counts.items()},
                  "localization": _rate(counts["localized"], counts["regions"]),
                  "automatic": _rate(counts["automatic_defects"], counts["defects"]),
                  "interception": _rate(counts["intercepted_defects"], counts["defects"])}
            for key, counts in sorted(sizes.items())
        },
        "localization_probability": localization,
        "matched_roi_scores": probability,
        "matched_roi_classification": _types(scores) if probability["known"] else None,
        "matched_roi_rates": _rates(scores),
        "roi_counts": distribution(len(row["record"]["objects"]) for row in predictions),
        "latency_ms": {"total": distribution(row["total_ms"] for row in predictions),
                       **{family: distribution(row["ms"][family] for row in predictions)
                          for family in ("detection", "classification", "anomaly")}},
        "undefined": ["mAP and background precision", "whole-image normal FPR and specificity", "verified normal",
                      "physical micro-defect recall", "defect segmentation and defect-mask mAP"],
    }
