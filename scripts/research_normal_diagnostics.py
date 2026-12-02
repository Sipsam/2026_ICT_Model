"""Replay Step 21 research-normal candidates without opening image or Test files."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from statistics import quantiles
from pathlib import Path

from ict_pipeline.evaluation.composition import match_image
from ict_pipeline.evaluation.external_region_metrics import _events
from ict_pipeline.evaluation.metrics import box_iou
from ict_pipeline.evaluation.prepared import read_artifact
from ict_pipeline.evaluation.prepared_population import ANOMALY_COHORTS
from ict_pipeline.inspection.portable import verify_portable
from ict_pipeline.inspection.visual import aggregate, decide
from ict_pipeline.inspection.visual_artifacts import ScorePolicy
from ict_pipeline.workspace import Workspace, digest_json

NORMAL, KNOWN, OTHER = ANOMALY_COHORTS
BUNDLE = "88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613"
ROLES = ("selection", "policy")
FAMILIES = ("detection", "classification", "anomaly")
NAMES = ("rf-large", "convnext", "patchcore")
STUDY = "outputs/step8-development/study"
MIDDLE = (0.8, 0.02, 0.05)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(workspace, receipt):
    row = read_artifact(workspace, receipt["reference"], "composition_predictions")
    require(row["artifact_fingerprint"] == receipt["fingerprint"]
            and len(row["rows"]) == row["count"] == receipt["count"], "Prediction cache does not match receipt")
    return row


def development(workspace, manifest, role, pins, bindings):
    caches = [read_pinned(workspace, pin) for pin in pins]
    detector, classifier, anomaly = caches
    for family, cache in zip(FAMILIES, caches, strict=True):
        key = cache["key"]
        require(key["role"] == role and key["dataset"] == manifest.config.dataset_identity
                and key["protocol"] == manifest.config.development_protocol_identity
                and key["population"] == detector["key"]["population"]
                and key["roi"] == detector["key"]["roi"]
                and key["score"]["model"]["sha256"] == manifest.components[family]["sha256"],
                "Prediction cohort, geometry, or checkpoint identity does not match")
        require(key["detector_prediction"] == (None if family == "detection" else pins[0]["fingerprint"]),
                "Predicted ROI cache is not bound to the selected detector predictions")

    crops = defaultdict(list)
    seen = set()
    for cls, ano in zip(classifier["rows"], anomaly["rows"], strict=True):
        require(cls["image"] == ano["image"] and cls["roi"] == ano["roi"]
                and cls["sample_id"] == ano["sample_id"] and cls["sample_id"] not in seen,
                "Predicted crop identities differ")
        seen.add(cls["sample_id"])
        crops[cls["source_image_id"]].append((cls, ano))
    for row in detector["rows"]:
        events = match_image(row)
        pairs = crops.pop(row["source_image_id"], [])
        objects, boxes = [], []
        native = row.get("native_candidates", [])
        failed = row["status"] != "completed"
        capped = (sum(item["score"] >= 0.25 for item in row.get("detections", [])) > 100
                  or (len(native) >= 300 and min(item["score"] for item in native) >= 0.25))
        by_index = {cls["roi"]["candidate_index"]: (cls, ano) for cls, ano in pairs}
        require(len(by_index) == len(pairs), "Duplicate crop indices")
        for index, event in enumerate(events):
            pred = event["prediction"]
            box = pred["box"]
            cls, ano = by_index.pop(index, (None, None))
            if cls:
                require(all(row.get(key) == value for key, value in cls["image"].items())
                        and cls["roi"]["original_box"] == box,
                        "Crop image or detection geometry differs")
            cls_ok = bool(cls and cls["status"] == "completed")
            ano_ok = bool(ano and ano["status"] == "completed")
            localization = bindings[0].values([pred["score"]])[0]
            c = 1 - bindings[1].values([cls["raw_logits"]])[0][0] if cls_ok else None
            a = bindings[2].values([ano["raw_anomaly_score"]])[0] if ano_ok else None
            c_signal = bindings[1].policy_signal(c) if cls_ok else None
            a_signal = bindings[2].policy_signal(a) if ano_ok else None
            normal = cls_ok and cls["predicted_class_id"] == 0 and c_signal is False
            label = cls["class_order"][cls["predicted_class_id"]] if cls_ok and c_signal else None
            roi_failed = not (cls_ok and ano_ok)
            decision = decide(detector=None, classification=label if label != "normal" else None,
                              anomaly=a_signal, failures=roi_failed, missing=["quality_unknown", "domain_unknown"],
                              conflict_policy="review_required", policies={}, classifier_normal=normal)
            objects.append({
                "target": event["target"], "match": event["state"], "classification": cls_ok, "anomaly": ano_ok,
                "decision": decision, "failed": roi_failed, "normal": normal, "anomaly_signal": a_signal,
                "localization_signal": bindings[0].policy_signal(localization), "scores": (localization, c, a),
                "border": bool(cls and touches_frame(cls["roi"])),
                "overlap": any(box_iou(box, old) >= 0.90 for old in boxes),
            })
            boxes.append(box)
        require(not by_index, "Unused crop prediction")
        incomplete = failed or capped or any(obj["failed"] for obj in objects)
        verdict, _ = aggregate(objects, [{"stage": "replay"}] if incomplete else [], "unknown", "unknown", "unknown",
                               detector_completed=not failed)
        yield ("incomplete" if incomplete else "complete", verdict, objects,
               [t["anomaly_cohort"] for t in row["targets"]], False)
    require(not crops, "Unused predicted crop images")


def touches_frame(roi):
    left, top, right, bottom = roi["crop_bounds"]
    width, height = roi["original_size"]
    return left == 0 or top == 0 or right == width or bottom == height


def eligible(obj, thresholds, geometry):
    action = obj["decision"]
    scores = obj["scores"]
    available = all(value is not None and isfinite(value) and 0 <= value <= 1 for value in scores)
    if (action["rule"] != "missing_evidence" or action["state"] != "review_required"
            or not set(action["missing_evidence"]) <= {"quality_unknown", "domain_unknown"}
            or action["supporting_evidence"] or action["conflicting_evidence"] or obj["failed"] or not obj["normal"]
            or obj["anomaly_signal"] is not False or obj["localization_signal"] is not True or not available):
        return False
    if geometry and (obj["border"] or obj["overlap"]):
        return False
    floor, cls, ano = thresholds
    return scores[0] >= floor and scores[1] <= cls and scores[2] <= ano


def assess(images, thresholds=None, geometry=False):
    counts = Counter()
    for execution, verdict, objects, targets, spike in images:
        by_index = {obj["target"]: obj for obj in objects if obj["target"] is not None}
        accepted = [bool(thresholds and eligible(obj, thresholds, geometry)) for obj in objects]
        accepted_ids = {obj["target"] for obj, yes in zip(objects, accepted, strict=True) if yes}
        accepted_image = execution == "complete" and verdict == "review_required" and bool(accepted) and all(accepted)
        has_defect = spike or any(label in (KNOWN, OTHER) for label in targets)
        evidence = any(obj["decision"]["unknown_anomaly"] for obj in objects)
        counts.update(images=1, image_normal=accepted_image, image_defective=verdict == "defective",
                      image_review=verdict == "review_required" and not accepted_image,
                      image_failed=verdict == "inference_failed", image_no_roi=not objects,
                      image_partial=execution == "incomplete" and verdict != "inference_failed",
                      defect_images=has_defect, false_normal_images=accepted_image and has_defect,
                      defect_images_intercepted=has_defect and (evidence or verdict == "defective"),
                      false_normal_images_with_miss=accepted_image and any(
                          i not in by_index and label in (KNOWN, OTHER) for i, label in enumerate(targets)),
                      accepted_spike_images=accepted_image and spike,
                      accepted_images_with_missed_target=accepted_image and len(by_index) < len(targets),
                      accepted_images_with_unknown_roi=accepted_image and any(obj["target"] is None for obj in objects))
        for obj, yes in zip(objects, accepted, strict=True):
            state = obj["decision"]["state"]
            counts.update(rois=1, roi_normal=yes, roi_defective=state == "defective",
                          roi_review=state == "review_required" and not yes, roi_failed=state == "inference_failed",
                          anomaly_review=obj["decision"]["unknown_anomaly"], conflicts=bool(obj["decision"]["conflicting_evidence"]),
                          accepted_unknown_roi=yes and obj["target"] is None, accepted_border=yes and obj["border"],
                          accepted_overlap=yes and obj["overlap"], accepted_duplicate=yes and obj["match"] == "duplicate",
                          accepted_ambiguous=yes and obj["match"] == "ambiguous")
        matched_defect_evidence = False
        for index, label in enumerate(targets):
            obj = by_index.get(index)
            action = obj["decision"] if obj else {}
            automatic = action.get("state") == "defective"
            intercepted = automatic or bool(action.get("unknown_anomaly"))
            counts[f"{label}_total"] += 1
            counts[f"{label}_miss"] += obj is None
            counts[f"{label}_automatic_defect"] += automatic
            counts[f"{label}_intercepted"] += intercepted
            counts[f"{label}_accepted"] += index in accepted_ids
            matched_defect_evidence |= label in (KNOWN, OTHER) and intercepted
            if label in (KNOWN, OTHER) and obj and not automatic:
                counts[f"{label}_nonauto_classifier_normal"] += obj["normal"]
                counts[f"{label}_nonauto_low_anomaly"] += obj["anomaly_signal"] is False
                counts[f"{label}_nonauto_missing_anomaly"] += obj["anomaly_signal"] is None
        counts["defect_images_with_matched_evidence"] += matched_defect_evidence
    return dict(counts)


def rates(counts, baseline):
    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    errors = counts.get(f"{KNOWN}_accepted", 0) + counts.get(f"{OTHER}_accepted", 0)
    annotated_defects = counts.get(f"{KNOWN}_total", 0) + counts.get(f"{OTHER}_total", 0)
    accepted_images = counts["image_normal"]
    return {
        "roi_normal": rate(counts["roi_normal"], counts["rois"]),
        "supplier_normal_coverage": rate(counts.get(f"{NORMAL}_accepted", 0), counts.get(f"{NORMAL}_total", 0)),
        "known_false_normal": rate(counts.get(f"{KNOWN}_accepted", 0), counts.get(f"{KNOWN}_total", 0)),
        "other_false_normal": rate(counts.get(f"{OTHER}_accepted", 0), counts.get(f"{OTHER}_total", 0)),
        "observed_defect_fraction_among_normal_rois": rate(errors, counts["roi_normal"]),
        "roi_review": rate(counts["roi_review"], counts["rois"]),
        "automatic_defect_recall": rate(
            counts.get(f"{KNOWN}_automatic_defect", 0) + counts.get(f"{OTHER}_automatic_defect", 0), annotated_defects),
        "defect_evidence_interception": rate(
            counts.get(f"{KNOWN}_intercepted", 0) + counts.get(f"{OTHER}_intercepted", 0), annotated_defects),
        "supplier_normal_automatic_defect_fpr": rate(
            counts.get(f"{NORMAL}_automatic_defect", 0), counts.get(f"{NORMAL}_total", 0)),
        "image_normal": rate(accepted_images, counts["images"]),
        "image_false_normal": rate(counts["false_normal_images"], counts["defect_images"]),
        "observed_defect_fraction_among_normal_images": rate(counts["false_normal_images"], accepted_images),
        "zero_false_normal_upper_95_among_normal_images": (
            1 - 0.05 ** (1 / accepted_images) if accepted_images and not counts["false_normal_images"] else None),
        "image_review_reduction": rate(baseline["image_review"] - counts["image_review"], baseline["image_review"]),
        "image_interception_any_roi_evidence": rate(counts["defect_images_intercepted"], counts["defect_images"]),
        "image_interception_matched_defect_evidence": rate(
            counts["defect_images_with_matched_evidence"], counts["defect_images"]),
    }


def score_distribution(images):
    rois = [obj for _, _, objects, _, _ in images for obj in objects]
    columns = zip(*(obj["scores"] for obj in rois), strict=True)
    result = {}
    for name, scores in zip(FAMILIES, columns, strict=True):
        valid = sorted(value for value in scores if value is not None)
        result[name] = {"count": len(valid), "missing": len(rois) - len(valid)}
        if len(valid) >= 2:
            result[name]["min_q1_median_q3_max"] = [valid[0], *quantiles(valid, method="inclusive"), valid[-1]]
    return result


def external(workspace, manifest):
    results, provenance = {}, {}
    for name in ("soldef", "ulger", "pcbspdefect"):
        protocol = json.loads(workspace.path(f"data/external/step9/{name}/protocol.json").read_bytes())
        identity = protocol.pop("identity")
        root = workspace.path(f"outputs/evaluation/step9-{name}")
        raw = (root / "predictions.json").read_bytes()
        report = json.loads((root / "report.json").read_bytes())
        predictions = json.loads(raw)
        require(identity == digest_json(protocol) == report["protocol"] == predictions["protocol"]
                and report["predictions_sha256"] == sha256(raw).hexdigest()
                and protocol["development_dataset"] == manifest.config.dataset_identity
                and protocol["development_protocol"] == manifest.config.development_protocol_identity
                and protocol["bundle_id"] == report["bundle_id"] == manifest.source.bundle_id,
                "External diagnostic fingerprint differs")
        population = {row["id"]: row for row in protocol["population"]}
        rows = predictions["rows"]
        require(len(set(row["id"] for row in rows)) == len(rows), "Duplicate external prediction")
        provenance[name] = {"protocol": identity, "predictions_sha256": report["predictions_sha256"],
                            "protocol_rows": len(population), "predicted_rows": len(rows)}
        if name != "soldef":
            results[name] = [(population[row["id"]]["target"], row) for row in rows]
            continue
        require(list(population) == [row["id"] for row in rows], "Original-image coverage differs")
        images = []
        for row in rows:
            record = row["record"]
            sample = population[row["id"]]
            targets, events = _events(sample, record)
            labels = [{"normal": NORMAL, "misalignment": KNOWN, "other_defect": OTHER}.get(
                target["target"], "unknown") for target in targets]
            objects = []
            for event, obj in events:
                c, a = obj["classification"] or {}, obj["anomaly"] or {}
                objects.append({
                    "target": event["target"], "match": event["state"], "decision": obj["decision"],
                    "failed": bool(obj["failures"]), "normal": obj["research_normal_candidate"],
                    "anomaly_signal": a.get("anomaly_signal"), "localization_signal": obj["detector"]["localization_signal"],
                    "scores": (obj["detector"]["calibrated_score"], c.get("calibrated_defect_score"),
                               a.get("calibrated_score")),
                    "border": touches_frame(obj["roi"]), "overlap": bool(obj["overlapping_rois"]),
                })
            require(len(objects) == len(record["objects"]), "External ROI matching did not preserve every prediction")
            images.append((record["execution"], record["state"], objects, labels,
                           any(target["target"] == "spike" for target in sample["targets"])))
        results[name] = images
    return results, provenance


def crop_diagnostic(rows, thresholds):
    _, cls, ano = thresholds
    counts = Counter()
    for target, row in rows:
        c, a = row["classification"] or {}, row["anomaly"] or {}
        cs, ans = c.get("calibrated_defect_score"), a.get("calibrated_score")
        counts[target] += 1
        counts[target + "_component_normal"] += bool(
            c.get("predicted_class") == "normal" and not c["failures"] and not a.get("failures")
            and cs is not None and 0 <= cs <= cls and ans is not None and 0 <= ans <= ano)
    return dict(counts)


def run(workspace):
    manifest = verify_portable(workspace.path(f"outputs/portable-bundles/{BUNDLE}"), BUNDLE)
    selection = read_artifact(workspace, f"{STUDY}/selection.json", "composition_selection")
    require(tuple(selection["shortlist"]["primary"]) == NAMES, "Frozen composition differs")
    bindings, policy_pins = [], []
    for family, name in zip(FAMILIES, NAMES, strict=True):
        calibration = read_artifact(workspace, f"{STUDY}/calibration-{family}.json", "calibration")
        policy = read_artifact(workspace, f"{STUDY}/policy-{family}.json", "policy")
        component = manifest.components[family]
        require(calibration["artifact_fingerprint"] == component["calibration_fingerprint"]
                and policy["artifact_fingerprint"] == component["policy_fingerprint"]
                and policy["calibration_fingerprint"] == calibration["artifact_fingerprint"],
                "P0 calibration or policy differs")
        bindings.append(ScorePolicy(calibration, policy))
        policy_pins.append(policy["predictions"]["scored"])
    selections = [selection["cache"][NAMES[0]][name] for name in NAMES]
    datasets, provenance = {}, {}
    for role, pins in zip(ROLES, (selections, policy_pins), strict=True):
        provenance[role] = [{"fingerprint": pin["fingerprint"], "count": pin["count"],
                             "available": workspace.path(pin["reference"]).is_file()} for pin in pins]
        if all(pin["available"] for pin in provenance[role]):
            datasets[role] = list(development(workspace, manifest, role, pins, bindings))
    diagnostics, external_pins = external(workspace, manifest)
    baseline = {role: assess(images) for role, images in datasets.items()}
    baseline["soldef"] = assess(diagnostics["soldef"])
    floor = bindings[0].policy["search"]["selected"]["threshold"]
    candidates = []
    for geometry in (False, True):
        for thresholds in product((floor, 0.50, 0.70, 0.80, 0.90, 0.95),
                                  (0.005, 0.01, 0.02, 0.05, 0.10, 0.20), (0.01, 0.02, 0.05, 0.10, 0.20)):
            candidates.append(candidate(datasets, thresholds, geometry))

    def acceptable(result):
        return result["image_normal"] > 0 and not (
            result["false_normal_images"] or result[f"{KNOWN}_accepted"] or result[f"{OTHER}_accepted"])
    qualified = [c for c in candidates if "selection" in c and acceptable(c["selection"])]
    ranked = sorted(qualified, key=lambda c: (
        c["selection"]["image_normal"], c["selection"][f"{NORMAL}_accepted"], c["geometry"],
        c["thresholds"][0], -c["thresholds"][2], -c["thresholds"][1]), reverse=True)
    selected = ranked[0] if ranked else None
    ablations = [candidate(datasets, t, False) for t in (
        (floor, MIDDLE[1], MIDDLE[2]), (MIDDLE[0], 1, MIDDLE[2]), (MIDDLE[0], MIDDLE[1], 1))]
    for entry in candidates + ablations:
        entry["external"] = {
            name: assess(rows, entry["thresholds"], entry["geometry"]) if name == "soldef"
            else crop_diagnostic(rows, entry["thresholds"]) for name, rows in diagnostics.items()}
        entry["rates"] = {}
        for role, original in baseline.items():
            result = entry["external"][role] if role == "soldef" else entry[role]
            entry["rates"][role] = rates(result, original)
            for key in ("roi_defective", "image_defective", "anomaly_review", "conflicts", "roi_failed",
                        "image_failed", "image_partial", "image_no_roi", "defect_images_intercepted"):
                require(result[key] == original[key], f"P0 preservation failed for {role}/{key}")
    accepted = bool(selected and "policy" in selected and acceptable(selected["policy"])
                    and not selected["external"]["soldef"]["false_normal_images"])
    return {"bundle": BUNDLE, "prepared_dataset": manifest.config.dataset_identity,
            "development_protocol": manifest.config.development_protocol_identity, "cache_pins": provenance,
            "external_pins": external_pins, "baseline": baseline,
            "baseline_rates": {role: rates(counts, counts) for role, counts in baseline.items()},
            "score_distributions": {role: score_distribution(images) for role, images in datasets.items()},
            "candidates": candidates, "ablations": ablations,
            "selection_winner": selected, "release_gate_passed": accepted}


def candidate(datasets, thresholds, geometry):
    return {"thresholds": thresholds, "geometry": geometry,
            **{role: assess(images, thresholds, geometry) for role, images in datasets.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run(Workspace(args.workspace))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
