"""Metrics and bounded error review derived from persisted predictions."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..models.dataset import Object, Sample
from ..models.roi.metrics import summarize
from .contracts import MAX_DETECTIONS, EvaluationConfig, Prediction, Preprocessing
from .metrics import IOU_THRESHOLDS, _match, box_iou, detection_metrics
from .prepared_population import ANOMALY_COHORTS, Task, class_order

METRICS_VERSION = 1


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def ranking(labels, scores) -> dict:
    if len(set(labels)) < 2:
        return {"auroc": None, "average_precision": None, "undefined": "requires positive and negative targets"}
    return {"auroc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores))}


def distribution(values) -> dict:
    values = list(values)
    result = {"count": len(values)}
    if values:
        result.update(zip(("min", "p05", "median", "p95", "max"),
                          np.quantile(values, (0, 0.05, 0.5, 0.95, 1)).tolist(), strict=True))
    return result


def classification(records: list[dict]) -> dict:
    classes = class_order(Task.CLASSIFICATION)
    matrix = [[0] * len(classes) for _ in classes]
    labels, scores = [], []
    for row in records:
        target = row["targets"][0]["class_id"]
        matrix[target][row["predicted_class_id"]] += 1
        labels.append(target)
        scores.append(row["raw_class_scores"])
    result = summarize(matrix, None)
    del result["loss"]
    for index, (name, entry) in enumerate(result["per_class"].items()):
        entry.update(ranking([label == index for label in labels], [row[index] for row in scores]))
    entries = list(result["per_class"].values())
    recall = [entry["recall"] for entry in entries if entry["support"]]
    aps = [entry["average_precision"] for entry in entries if entry["average_precision"] is not None]
    fpr = result["false_positive_rate"]
    result.update(
        class_order=classes, balanced_accuracy=mean(recall) if recall else None,
        weighted_f1=ratio(sum(entry["f1"] * entry["support"] for entry in entries if entry["support"]), len(labels)),
        macro_average_precision=mean(aps) if aps else None,
        macro_average_precision_classes=len(aps), normal_specificity=1 - fpr if fpr is not None else None,
        defect_recall=result["known_defect_recall"],
        binary_score="1 - softmax(normal); fixed binary decisions collapse six-class argmax",
        binary_ranking=ranking([label != 0 for label in labels], [1 - row[0] for row in scores]),
        undefined_policy="Null for zero denominators or absent target classes. Macro averages use defined classes.",
    )
    return result


def detection_candidates(row: dict, score_floor: float, *, per_class: bool = True) -> list[dict]:
    counts = defaultdict(int)
    result = []
    for pred in sorted(row["detections"], key=lambda pred: -pred["score"]):
        key = pred["class_id"] if per_class else 0
        if pred["score"] >= score_floor and counts[key] < MAX_DETECTIONS:
            counts[key] += 1
            result.append(pred)
    return result


def detection_matches(row: dict, candidates: list[dict], iou: float, *, class_aware: bool):
    return list(_match((
        tuple(box_iou(pred["box"], gt["box"]) if not class_aware or pred["class_id"] == gt["class_id"] else -1
              for gt in row["targets"])
        for pred in candidates
    ), iou))


def detection(records: list[dict], task: Task, profile) -> dict:
    samples, predictions = [], {}
    local_tp, local_fn, duplicates = 0, 0, 0
    recalled = {name: [0] * len(IOU_THRESHOLDS) for name in class_order(task)}
    for row in records:
        key = row["source_image_id"]
        size = tuple(row["original_size"])
        objects = []
        for gt in row["targets"]:
            x0, y0, x1, y1 = gt["box"]
            objects.append(Object(gt["class_id"] + 1, (x0, y0, x1 - x0, y1 - y0)))
        samples.append(Sample(Path(key), *size, tuple(objects)))
        predictions[key] = Prediction(
            key, tuple(tuple(pred["box"]) for pred in row["detections"]),
            tuple(pred["class_id"] + 1 for pred in row["detections"]),
            tuple(pred["score"] for pred in row["detections"]),
            Preprocessing(size, tuple(row["coordinate_metadata"]["input_size"]), row["coordinate_metadata"]["resize"]),
        )
        ranked = detection_candidates(row, profile.score_floor)
        fixed = [pred for pred in ranked if pred["score"] >= profile.confidence]
        local = detection_candidates(row, profile.confidence, per_class=False)
        hits = sum(match is not None for match in detection_matches(row, local, profile.match_iou, class_aware=False))
        local_tp += hits
        local_fn += len(objects) - hits
        matches = detection_matches(row, fixed, profile.match_iou, class_aware=True)
        duplicates += sum(
            match is None and any(pred["class_id"] == gt["class_id"] and box_iou(pred["box"], gt["box"]) >= profile.match_iou
                                  for gt in row["targets"])
            for pred, match in zip(fixed, matches, strict=True)
        )
        names = class_order(task)
        overlaps = [
            tuple(box_iou(pred["box"], gt["box"]) if pred["class_id"] == gt["class_id"] else -1 for gt in row["targets"])
            for pred in ranked
        ]
        for index, iou in enumerate(IOU_THRESHOLDS):
            for pred, match in zip(ranked, _match(overlaps, iou), strict=True):
                if match is not None:
                    recalled[names[pred["class_id"]]][index] += 1
    config = EvaluationConfig(score_floor=profile.score_floor, confidence=profile.confidence, match_iou=profile.match_iou)
    metrics = detection_metrics(tuple(samples), predictions, config, classes=dict(enumerate(class_order(task), 1)))
    ar = []
    for row in metrics["per_class"]:
        row["class_id"] -= 1
        support = row["ground_truth_objects"]
        row["average_recall"] = ratio(mean(recalled[row["name"]]), support)
        if support:
            ar.append(row["average_recall"])
        else:
            row["recall"] = None
    metrics.update(
        average_recall=mean(ar) if ar else None, localization_recall=ratio(local_tp, local_tp + local_fn),
        matched_annotated_regions=local_tp, missed_annotated_regions=local_fn,
        duplicate_detection_count=duplicates, background_verified=False,
        matching={"method": "score-descending greedy one-to-one, highest IoU then last GT index",
                  "max_per_image_class": MAX_DETECTIONS, "localization_max_per_image": MAX_DETECTIONS,
                  "ap_iou": IOU_THRESHOLDS, "fixed_iou": profile.match_iou,
                  "capture_floor": profile.score_floor, "operating_confidence": profile.confidence,
                  "ap_interpolation": "101 recall points, all areas; backend postprocessing precedes metric caps"},
    )
    return metrics


def anomaly(records: list[dict], threshold: float | None) -> dict:
    normal, known, other = ([row["raw_anomaly_score"] for row in records if row["cohort"] == cohort]
                            for cohort in ANOMALY_COHORTS)

    def compare(defect):
        return {"normal": len(normal), "defect": len(defect),
                **ranking([0] * len(normal) + [1] * len(defect), normal + defect)}

    result = {"cohorts": dict(zip(ANOMALY_COHORTS, map(distribution, (normal, known, other)), strict=True)),
              "known_vs_normal": compare(known), "other_vs_normal": compare(other),
              "all_eligible_vs_normal": compare(known + other), "threshold": threshold}
    if threshold is not None:
        fp, known_tp, other_tp = (sum(score >= threshold for score in scores) for scores in (normal, known, other))
        defect = len(known) + len(other)
        tp = known_tp + other_tp
        result.update(normal_false_positive_rate=ratio(fp, len(normal)), known_defect_recall=ratio(known_tp, len(known)),
                      other_defect_recall=ratio(other_tp, len(other)), false_negative_rate=ratio(defect - tp, defect),
                      confusion_matrix=[[len(normal) - fp, fp], [defect - tp, tp]])
    return result


def error_review(records: list[dict], task: Task, profile) -> dict:
    examples = defaultdict(list)
    for row in records:
        reference = {key: row[key] for key in ("source_image_id", "group_id", "original_image", "object_id")}
        if task == Task.CLASSIFICATION:
            truth, guess = row["targets"][0]["class_id"], row["predicted_class_id"]
            confidence = row["raw_class_scores"][guess]
            if truth == guess:
                examples["low_confidence_correct"].append((-confidence, reference))
            else:
                kind = "false_normal" if guess == 0 else "false_defect" if truth == 0 else "incorrect_defect_type"
                for label in (kind, "high_confidence_incorrect"):
                    examples[label].append((confidence, reference))
        elif task == Task.ANOMALY:
            names = ("high_scoring_normal", "low_scoring_known_defect", "low_scoring_other_defect")
            index = ANOMALY_COHORTS.index(row["cohort"])
            score = row["raw_anomaly_score"]
            examples[names[index]].append((score if index == 0 else -score, reference))
        else:
            candidates = detection_candidates(row, profile.confidence)
            matches = detection_matches(row, candidates, profile.match_iou, class_aware=True)
            local = detection_candidates(row, profile.confidence, per_class=False)
            localized = set(detection_matches(row, local, profile.match_iou, class_aware=False))
            for index, gt in enumerate(row["targets"]):
                if index not in localized:
                    examples["missed_annotated_region"].append((0, {**reference, "object_id": gt["object_id"]}))
            for pred, match in zip(candidates, matches, strict=True):
                if match is not None:
                    continue
                best = max(row["targets"], key=lambda gt: box_iou(pred["box"], gt["box"]))
                overlap = box_iou(pred["box"], best["box"])
                duplicate = any(gt["class_id"] == pred["class_id"] and box_iou(pred["box"], gt["box"]) >= profile.match_iou
                                for gt in row["targets"])
                kind = ("duplicate_detection" if duplicate else "incorrect_class" if overlap >= profile.match_iou
                        else "poor_localization" if overlap > 0 else "unmatched_prediction")
                examples[kind].append((pred["score"], {**reference, "object_id": best["object_id"] if overlap else None,
                                                       "prediction": pred, "best_iou": overlap}))
    return {kind: {"count": len(rows), "examples": [
        {"rank_value": score, **ref} for score, ref in sorted(rows, key=lambda item: -item[0])[:profile.error_limit]
    ]} for kind, rows in examples.items()}


def group_interval(records: list[dict], task: Task, profile) -> dict:
    """Resample whole prepared groups with replacement, preserving objects and source images."""
    groups = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    metric = ("accuracy" if task == Task.CLASSIFICATION else "pooled_auroc" if task == Task.ANOMALY
              else "localization_recall")
    result = {"metric": metric, "method": "95% group percentile bootstrap", "seed": profile.bootstrap_seed,
              "replicates": profile.bootstrap_replicates, "interval": None, "defined_replicates": 0}
    if len(groups) < 2:
        return {**result, "undefined": "requires at least two groups"}
    rng = np.random.default_rng(profile.bootstrap_seed)
    values = list(groups.values())
    estimates = []
    if task == Task.ANOMALY:
        labels = [row["targets"][0]["class_id"] for group in values for row in group]
        scores = [row["raw_anomaly_score"] for group in values for row in group]
        index = np.repeat(np.arange(len(values)), [len(group) for group in values])
        for _ in range(profile.bootstrap_replicates):
            weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)))[index]
            if len(set(np.asarray(labels)[weights > 0])) == 2:
                estimates.append(roc_auc_score(labels, scores, sample_weight=weights))
    else:
        if task == Task.CLASSIFICATION:
            counts = [(sum(row["predicted_class_id"] == row["targets"][0]["class_id"] for row in group),
                       len(group)) for group in values]
        else:
            counts = [(sum(sum(hit is not None for hit in detection_matches(
                row, detection_candidates(row, profile.confidence, per_class=False), profile.match_iou,
                class_aware=False)) for row in group), sum(len(row["targets"]) for row in group)) for group in values]
        for _ in range(profile.bootstrap_replicates):
            correct, total = np.asarray(counts)[rng.integers(len(values), size=len(values))].sum(axis=0)
            estimates.append(correct / total)
    result["defined_replicates"] = len(estimates)
    if len(estimates) >= 2:
        result["interval"] = np.quantile(estimates, (0.025, 0.975)).tolist()
    else:
        result["undefined"] = "fewer than two defined bootstrap replicates"
    return result
