"""Metrics for external crop transfer diagnostics."""

from collections import Counter
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.prepared_dataset import CLASSIFICATION_CLASSES
from .contracts import EvaluationError
from .prepared_calibration import _binary_probability, _categorical
from .prepared_metrics import distribution, ranking, ratio

KNOWN = set(CLASSIFICATION_CLASSES) - {"normal"}


def _rate(positive, eligible):
    numerator = sum(positive(row) for row in eligible)
    return {"numerator": numerator, "denominator": len(eligible), "rate": ratio(numerator, len(eligible))}


def _rates(rows):
    normal = [row for row in rows if row["target"] == "normal"]
    defect = [row for row in rows if row["target"] != "normal"]
    known = [row for row in defect if row["target"] in KNOWN]
    other = [row for row in defect if row["target"] == "other_defect"]
    return {
        "classifier_threshold_recall": _rate(lambda row: row["classifier_signal"] is True, defect),
        "classifier_threshold_fnr": _rate(lambda row: row["classifier_signal"] is False, defect),
        "classifier_threshold_supplier_normal_fpr": _rate(lambda row: row["classifier_signal"] is True, normal),
        "classifier_argmax_recall": _rate(lambda row: row["guess"] in KNOWN, defect),
        "classifier_argmax_supplier_normal_fpr": _rate(lambda row: row["guess"] in KNOWN, normal),
        "anomaly_threshold_recall": _rate(lambda row: row["anomaly_signal"] is True, defect),
        "anomaly_threshold_supplier_normal_fpr": _rate(lambda row: row["anomaly_signal"] is True, normal),
        "classifier_threshold_known_recall": _rate(lambda row: row["classifier_signal"] is True, known),
        "classifier_threshold_other_recall": _rate(lambda row: row["classifier_signal"] is True, other),
        "anomaly_threshold_known_recall": _rate(lambda row: row["anomaly_signal"] is True, known),
        "anomaly_threshold_other_recall": _rate(lambda row: row["anomaly_signal"] is True, other),
        "either_threshold_evidence": _rate(lambda row: True in (row["classifier_signal"], row["anomaly_signal"]), defect),
        "other_defect_anomaly_only_evidence": _rate(
            lambda row: row["anomaly_signal"] is True and row["classifier_signal"] is False,
            other),
        "correct_type_at_classifier_threshold": _rate(
            lambda row: row["classifier_signal"] is True and row["guess"] == row["target"],
            known),
        "wrong_known_type_at_classifier_threshold": _rate(
            lambda row: row["classifier_signal"] is True and row["guess"] in KNOWN
            and row["guess"] != row["target"], known + other),
    }


def _bootstrap(rows, metrics, anomaly_rows):
    groups = {group: index for index, group in enumerate(sorted({row["group"] for row in rows}))}
    keys = tuple(metrics)
    counts = np.zeros((len(groups), len(keys), 2), dtype=int)
    for row in rows:
        for column, entry in enumerate(_rates([row]).values()):
            counts[groups[row["group"]], column] += (entry["numerator"], entry["denominator"])
    rng = np.random.default_rng(71900)
    replicates = {key: [] for key in (*keys, "anomaly_auroc", "anomaly_average_precision")}
    if len(groups) > 1:
        group_index = [groups[row["group"]] for row in anomaly_rows]
        labels = np.array([row["target"] != "normal" for row in anomaly_rows])
        scores = [row["anomaly_raw"] for row in anomaly_rows]
        for _ in range(500):
            weights = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            results = np.einsum("g,gkd->kd", weights, counts)
            for key, (numerator, denominator) in zip(keys, results, strict=True):
                if denominator:
                    replicates[key].append(numerator / denominator)
            sample_weights = weights[group_index]
            if len(set(labels[sample_weights > 0])) == 2:
                replicates["anomaly_auroc"].append(roc_auc_score(labels, scores, sample_weight=sample_weights))
                replicates["anomaly_average_precision"].append(
                    average_precision_score(labels, scores, sample_weight=sample_weights))
    return {key: {"interval": np.quantile(values, (0.025, 0.975)).tolist() if len(values) > 1 else None,
                  "defined_replicates": len(values)} for key, values in replicates.items()}


def _types(rows):
    supported = [name for name in CLASSIFICATION_CLASSES if any(row["target"] == name for row in rows)]
    population = [row for row in rows if row["target"] in supported]
    matrix = {target: dict(Counter(row["guess"] or "inference_failed" for row in population
                                  if row["target"] == target)) for target in supported}
    classes = {}
    for target, counts in matrix.items():
        correct = counts.get(target, 0)
        support = sum(counts.values())
        predicted = sum(entry.get(target, 0) for entry in matrix.values())
        classes[target] = {"correct": correct, "support": support, "predicted": predicted,
                           "recall": correct / support, "precision": ratio(correct, predicted),
                           "f1": 2 * correct / (support + predicted)}
    return {
        "truth_classes": supported, "per_class": classes, "confusion": matrix,
        "macro_f1_supported": mean(entry["f1"] for entry in classes.values()) if classes else None,
        "balanced_accuracy_supported": mean(entry["recall"] for entry in classes.values()) if classes else None,
        "scope": "mapped truth only; six output classes retained; other defects evaluated separately",
    }


def _scores(rows):
    known = [row for row in rows if row["target"] in KNOWN]
    normal = [row for row in rows if row["target"] == "normal"]
    other = [row for row in rows if row["target"] == "other_defect"]
    binary_only = [row for row in rows if row["target"] == "binary_defect"]
    defect = known + other + binary_only
    anomaly = [row for row in rows if row["anomaly_raw"] is not None]
    rankings = {}
    for name, cohort in (("all", rows), ("known", normal + known), ("other", normal + other)):
        available = [row for row in cohort if row["anomaly_raw"] is not None]
        labels = [row["target"] != "normal" for row in available]
        rankings[name] = {"positives": sum(labels), "negatives": len(labels) - sum(labels),
                          "eligible": len(cohort), **ranking(labels, [row["anomaly_raw"] for row in available])}
    scores = {}
    for name in ("class_raw", "class_calibrated", "anomaly_calibrated"):
        available = [row for row in rows if row[name] is not None]
        probs = np.array([row[name] for row in available])
        labels = np.array([row["target"] != "normal" for row in available], dtype=bool)
        binary = probs if name == "anomaly_calibrated" else 1 - probs[:, 0] if len(probs) else probs
        result = {"available": len(available), "eligible": len(rows),
                  "binary": _binary_probability(labels, binary, 10) if available else None}
        if name.startswith("class_"):
            mapped = np.array([row["target"] in CLASSIFICATION_CLASSES for row in available], dtype=bool)
            class_labels = [CLASSIFICATION_CLASSES.index(row["target"]) for row in available
                            if row["target"] in CLASSIFICATION_CLASSES]
            result["categorical"] = (_categorical(np.array(class_labels), probs[mapped], 10)
                                     if class_labels else None)
            result["categorical_available"] = len(class_labels)
        scores[name] = result
    return {
        "ranking": rankings, "probability_diagnostics": scores,
        "normal": len(normal), "defect": len(defect), "known": len(known), "other": len(other),
        "binary_defect_only": len(binary_only),
        "anomaly_distribution": {
            target: {name: distribution(row[name] for row in subset if row[name] is not None)
                     for name in ("anomaly_raw", "anomaly_calibrated")}
            for target, subset in (("normal", normal), ("known", known), ("other", other), ("binary_only", binary_only))
        },
    }, anomaly


def summarize(population, predictions):
    if [row["id"] for row in population] != [row["id"] for row in predictions]:
        raise EvaluationError("External predictions must cover the frozen population in order.")
    rows = []
    for sample, saved in zip(population, predictions, strict=True):
        classifier, anomaly = saved["classification"], saved["anomaly"]
        rows.append({
            **sample, "guess": classifier.get("predicted_class"), "classifier_signal": classifier.get("defect_signal"),
            "anomaly_signal": anomaly.get("anomaly_signal"), "anomaly_raw": anomaly.get("raw_score"),
            "anomaly_calibrated": anomaly.get("calibrated_score"), "class_raw": classifier.get("class_scores"),
            "class_calibrated": classifier.get("calibrated_class_scores"),
        })
    metrics = _rates(rows)
    scores, anomaly = _scores(rows)
    size = {}
    for lower, upper in ((0, 32), (32, 64), (64, 128), (128, None)):
        subset = [row for row in rows if min(row["size"]) >= lower and (upper is None or min(row["size"]) < upper)]
        size[f"{lower}-{upper or 'up'}"] = {"crops": len(subset), "rates": _rates(subset)}
    latency = {
        "total": distribution(row["total_ms"] for row in predictions),
        **{model: distribution(row["ms"][model] for row in predictions) for model in ("classification", "anomaly")},
    }
    return {
        "population": len(rows), "similarity_clusters": len({row["group"] for row in rows}),
        "source_label_counts": dict(Counter(row["source_label"] for row in rows)),
        "domain": {domain: _rates([row for row in rows if row["domain"] == domain])
                   for domain in sorted({row["domain"] for row in rows})},
        "rates": metrics, "type": _types(rows) if scores["known"] else None, "scores": scores,
        "intervals": _bootstrap(rows, metrics, anomaly), "crop_short_side_px": size,
        "crop_dimensions_px": {key: distribution(row["size"][index] for row in rows)
                               for index, key in enumerate(("width", "height"))},
        "latency_ms": latency,
        "failures": {model: sum(bool(row[model]["failures"]) for row in predictions)
                     for model in ("classification", "anomaly")},
        "unsupported": ["inspection-region localization", "end-to-end and whole-image decisions", "verified normal",
                        "physical defect sizes", "production product and capture-session strata"],
    }
