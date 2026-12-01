"""Replay the Step 8 cache for the Step 8.1 development study."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from ict_pipeline.config.settings import ResourceSettings
from ict_pipeline.evaluation import composition_metrics as metrics
from ict_pipeline.evaluation.composition import Candidates, Study, _fixed, capture
from ict_pipeline.evaluation.composition_study import validated_protocol
from ict_pipeline.evaluation.metrics import box_iou
from ict_pipeline.evaluation.prepared import read_artifact
from ict_pipeline.evaluation.prepared_calibration import apply_calibration
from ict_pipeline.evaluation.prepared_population import ANOMALY_COHORTS, Role
from ict_pipeline.inspection.visual import aggregate, decide
from ict_pipeline.workspace import Workspace, digest_json

NORMAL, KNOWN, OTHER = ANOMALY_COHORTS
POINTS = {"P0": "balanced", "P1": "recall_prioritized", "suppression": "review_minimized"}
BUDGETS = tuple(map(Fraction, ("0.0025", "0.005", "0.01", "0.02")))
FAMILIES = ("P2", "P3", "P4")
STUDY = {
    "population": "Existing Selection and Policy are development roles. Search on Policy only.",
    "fixed": "Use P0 classifier and anomaly review thresholds for all new families.",
    "P2": "Promote complete anomaly reviews at a higher calibrated anomaly threshold.",
    "P3": "P2 with calibrated classification normal probability strictly below 0.98.",
    "P4": "P2 with every legacy normal-versus-anomaly conflict still routed to review.",
    "search": "All attainable higher anomaly thresholds in Policy plus promotion disabled. "
              "Maximize binary hits, then minimize supplier-normal false defects and unassigned promotions, "
              "then prefer the higher threshold. Count complete ROIs only.",
    "budget": "Exact supplier-normal annotation rates; use the floor of budget times denominator.",
    "freeze": "Keep P0 unless a family searched at P0's exact Policy FPR improves binary recall "
              "with a positive paired group-bootstrap lower bound in both roles, "
              "without more supplier-normal automatic false defects, less evidence interception, "
              "fewer correctly typed hits, or more ROI reviews in either role, "
              "and still satisfies P0's 10% Policy supplier-normal evidence cap.",
    "uncertainty": "Paired percentile group bootstrap (2000 draws, seed 81), conditional on selected thresholds. "
                   "Intervals omit policy search uncertainty and do not measure independent generalization.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Roi:
    event: dict
    predicted: int | None
    normal_probability: float | None
    anomaly_score: float | None
    failed: bool
    classifier_seconds: float | None
    anomaly_seconds: float | None

    def signals(self, classifier, anomaly):
        normal_argmax = self.predicted == 0
        positive = (not normal_argmax if classifier is None else
                    self.normal_probability is not None and 1 - self.normal_probability >= classifier)
        return (
            metrics.CLASSES[self.predicted] if self.predicted and positive else None,
            self.anomaly_score >= anomaly if self.anomaly_score is not None and anomaly is not None else None,
            normal_argmax and not positive,
        )


def scored_images(data, names, calibrations=None):
    detector, classifier, anomaly = names
    scores = {}
    for name, key in ((classifier, "raw_logits"), (anomaly, "raw_anomaly_score")):
        valid = [row for row in data["rows"][name] if row["status"] == "completed"]
        if calibrations:
            values = apply_calibration(calibrations[name], [row[key] for row in valid])
            if name == classifier:
                values = values[:, 0]
        else:
            raw_key = "raw_class_scores" if name == classifier else key
            values = [row[raw_key][0] if name == classifier else row[raw_key] for row in valid]
        scores[name] = {row["sample_id"]: float(value) for row, value in zip(valid, values, strict=True)}
    for image, events in metrics.evidence(data, detector, classifier, anomaly):
        rois = []
        for event, c, a in events:
            key = event.get("roi_id")
            rois.append(Roi(
                event, c.get("predicted_class_id") if c else None, scores[classifier].get(key),
                scores[anomaly].get(key), bool(event.get("roi_failure") or not c or not a
                                              or c["status"] != "completed" or a["status"] != "completed"),
                c["seconds"] if c else None, a["seconds"] if a else None,
            ))
        yield image, rois


def promotable(roi, family, normal):
    return (
        family in FAMILIES and not roi.failed
        and (family != "P3" or roi.normal_probability < 0.98)
        and (family != "P4" or not normal)
    )


def decision(roi, classifier, anomaly, family, high):
    label, evidence, normal = roi.signals(classifier, anomaly)
    result = decide(detector=None, classification=label, anomaly=evidence, failures=roi.failed,
                    missing=["coverage_unverified"], conflict_policy="review_required",
                    policies={}, classifier_normal=normal)
    if result["unknown_anomaly"] and high is not None and roi.anomaly_score >= high and promotable(roi, family, normal):
        result.update(state="defective", rule="research_unknown_type")
    return result, normal


def image_state(image, entries):
    failures = [{"stage": "roi"} for roi, _ in entries if roi.failed]
    objects = [{"classification": roi.predicted is not None, "anomaly": roi.anomaly_score is not None,
                "decision": result} for roi, result in entries]
    state, _ = aggregate(objects, failures, "unknown", "unknown", "unknown",
                         detector_completed=image["status"] == "completed")
    return state


def summarize(images, classifier, anomaly, family="baseline", high=None):
    cohorts = {name: Counter() for name in ANOMALY_COHORTS}
    causes = {name: Counter() for name in ANOMALY_COHORTS}
    states, image_counts, duplicates = Counter(), Counter(), Counter()
    groups = defaultdict(Counter)
    durations = defaultdict(list)
    for image, rois in images:
        group = groups[image["group_id"]]
        entries, assigned = [], {}
        for roi in rois:
            result, normal = decision(roi, classifier, anomaly, family, high)
            entries.append((roi, result))
            state = result["state"]
            states[state] += 1
            states["total"] += 1
            states["model_failure"] += roi.failed
            states["research_normal_candidate"] += normal and roi.anomaly_score is not None and (
                roi.anomaly_score < anomaly if anomaly is not None else False
            ) and not roi.failed
            states["unknown_type"] += state == "defective" and result["defect_type"] is None
            target = roi.event["target"]
            if target is not None:
                require(target not in assigned, "One annotation received multiple assigned decisions.")
                assigned[target] = roi, result, normal
            else:
                states["unassigned_auto"] += state == "defective"
        defect_image = False
        for idx, target in enumerate(image["targets"]):
            cohort = target["anomaly_cohort"]
            counts, primary = cohorts[cohort], causes[cohort]
            counts["total"] += 1
            defect = cohort != NORMAL
            defect_image |= defect
            group["defect" if defect else "normal"] += 1
            if idx not in assigned:
                counts["miss"] += 1
                primary["detector_image_failure" if image["status"] != "completed" else "detector_miss"] += 1
                continue
            roi, result, normal = assigned[idx]
            state, label = result["state"], result["defect_type"]
            automatic = state == "defective"
            conflict = bool(result["conflicting_evidence"])
            blocked = automatic or result["unknown_anomaly"]
            correct = automatic and cohort == KNOWN and label == metrics.CLASSES[target["classification_target"]]
            known_type_on_other = automatic and cohort == OTHER and label is not None
            wrong = automatic and ((cohort == KNOWN and label is not None and not correct) or known_type_on_other)
            ambiguous = roi.event["state"] == "ambiguous"
            counts.update({
                "matched": 1, "ambiguous": ambiguous, "failed_roi": roi.failed, state: 1,
                "blocked": blocked, "positive_anomaly": roi.anomaly_score is not None and anomaly is not None
                and roi.anomaly_score >= anomaly, "anomaly_review": state == "review_required" and blocked,
                "conflict_review": state == "review_required" and conflict, "correct_type": correct,
                "wrong_type": wrong, "unknown_type": automatic and label is None,
                "classifier_normal_argmax": roi.predicted == 0,
                "classifier_defect_below_threshold": bool(roi.predicted and roi.signals(classifier, anomaly)[0] is None),
                "research_normal_candidate": normal and roi.anomaly_score is not None and anomaly is not None
                and roi.anomaly_score < anomaly and not roi.failed,
                "low_confidence_review": state == "review_required" and not blocked and bool(roi.predicted),
            })
            if automatic:
                primary["automatic_unknown" if label is None else "automatic_correct_type" if correct else
                        "automatic_type_error" if wrong else "automatic_supplier_normal"] += 1
                group["hits" if defect else "false"] += 1
            elif state == "inference_failed":
                primary["roi_failure"] += 1
            elif blocked:
                primary["anomaly_review_conflict" if conflict else "anomaly_review"] += 1
            elif state == "normal":
                primary["actual_normal"] += 1
            else:
                primary["normal_argmax_review" if roi.predicted == 0 else "low_confidence_review"] += 1
        state = image_state(image, entries)
        image_counts["total"] += 1
        image_counts[state] += 1
        image_counts["with_defect_annotations"] += defect_image
        image_counts["annotated_defect_auto"] += defect_image and state == "defective"
        image_counts["annotated_defect_actual_normal"] += defect_image and state == "normal"
        image_counts["research_normal_candidate"] += bool(entries) and all(
            roi.signals(classifier, anomaly)[2] and roi.anomaly_score is not None and anomaly is not None
            and roi.anomaly_score < anomaly and not roi.failed for roi, _ in entries
        )
        without_duplicates = []
        for roi, result in entries:
            if roi.event["state"] != "duplicate":
                without_duplicates.append((roi, result))
                continue
            state_of_roi = result["state"]
            duplicates["total"] += 1
            duplicates[state_of_roi] += 1
            duplicates["anomaly_review"] += state_of_roi == "review_required" and result["unknown_anomaly"]
            overlap = [idx for idx, target in enumerate(image["targets"])
                       if box_iou(roi.event["prediction"]["box"], target["box"]) >= 0.5]
            duplicates["multiple_annotation_overlaps"] += len(overlap) > 1
            duplicates["any_supplier_normal_overlap"] += any(
                image["targets"][idx]["anomaly_cohort"] == NORMAL for idx in overlap
            )
            duplicates["auto_only_supplier_normal_overlap"] += state_of_roi == "defective" and bool(overlap) and all(
                image["targets"][idx]["anomaly_cohort"] == NORMAL for idx in overlap
            )
            anchors = [assigned[idx][1] for idx in overlap if idx in assigned]
            duplicates["state_or_type_disagreement"] += any(
                (anchor["state"], anchor["defect_type"]) != (state_of_roi, result["defect_type"]) for anchor in anchors
            )
            for name, seconds in (("classifier", roi.classifier_seconds), ("anomaly", roi.anomaly_seconds)):
                if seconds is not None:
                    durations[name].append(seconds)
        counterfactual = image_state(image, without_duplicates)
        if counterfactual != state:
            duplicates[f"image_{state}_to_{counterfactual}"] += 1
            duplicates["changed_defect_annotation_images"] += defect_image
    for name, counts in cohorts.items():
        require(sum(causes[name].values()) == counts["total"] == counts["matched"] + counts["miss"],
                "Cohort denominator does not reconcile.")
        counts["no_positive_evidence"] = counts["total"] - counts["blocked"]
    for name, seconds in durations.items():
        duplicates[f"{name}_calls"] = len(seconds)
        duplicates[f"{name}_total_seconds"] = sum(seconds)
        duplicates[f"{name}_mean_ms"] = mean(seconds) * 1000
    require(states["total"] == sum(states[key] for key in ("normal", "defective", "review_required", "inference_failed")),
            "ROI decisions do not reconcile.")
    return {
        "classifier": classifier, "anomaly_review": anomaly, "anomaly_auto": high, "family": family,
        "cohorts": cohorts, "primary_causes": causes, "rois": states, "images": image_counts, "duplicates": duplicates,
    }, groups


def compare_legacy(report, legacy):
    """Check exact counts and same-denominator rates against stored Step 8 decisions."""
    for name, old in legacy["cohorts"].items():
        new = report["cohorts"][name]
        require(old == {"total": new["total"], "automatic": new["defective"], "blocked": new["blocked"],
                        "review": new["review_required"]}, f"Legacy cohort differs for {name}.")
    rois = report["rois"]
    for old, new in (("review_rate", "review_required"), ("automatic_decision_coverage", "defective"),
                     ("inference_failure_count", "model_failure")):
        value = rois[new] if old == "inference_failure_count" else rois[new] / rois["total"]
        require(legacy[old] == value, f"Legacy metric differs for {old}.")
    matched_candidates = sum(c["research_normal_candidate"] for c in report["cohorts"].values())
    require(legacy["automatic_normal_candidate_coverage"] == matched_candidates / rois["total"],
            "Legacy normal candidate metric differs.")
    require(legacy["correct_type_and_localization"] == report["cohorts"][KNOWN]["correct_type"],
            "Legacy correct typing differs.")
    for state in ("normal", "defective", "review_required", "inference_failed"):
        require(legacy["image"].get(state, 0) == report["images"][state], f"Legacy image state differs for {state}.")


def search(images, classifier, anomaly, family, allowances):
    promotions = defaultdict(Counter)
    for image, rois in images:
        for roi in rois:
            label, evidence, normal = roi.signals(classifier, anomaly)
            if not (evidence and not label and roi.anomaly_score > anomaly and promotable(roi, family, normal)):
                continue
            idx = roi.event["target"]
            cohort = image["targets"][idx]["anomaly_cohort"] if idx is not None else "unassigned"
            promotions[roi.anomaly_score][cohort] += 1
    counts = Counter()
    winners = {allowance: ((0, 0, 0, float("inf")), None) for allowance in allowances if allowance >= 0}
    for score, hits in sorted(promotions.items(), reverse=True):
        counts.update(hits)
        rank = counts[KNOWN] + counts[OTHER], -counts[NORMAL], -counts["unassigned"], score
        for allowance, (best, _) in winners.items():
            if counts[NORMAL] <= allowance and rank > best:
                winners[allowance] = rank, score
    return {allowance: score for allowance, (_, score) in winners.items()}


def bootstrap(baseline, candidate):
    rng = np.random.default_rng(81)
    keys = ("defect", "normal", "hits", "false")
    left = np.array([[baseline[group][key] for key in keys] for group in sorted(baseline)])
    right = np.array([[candidate[group][key] for key in keys] for group in sorted(baseline)])
    require(np.array_equal(left[:, :2], right[:, :2]), "Bootstrap cohorts differ.")
    totals = np.array([np.concatenate((left[idx, :2], (right - left)[idx, 2:]), axis=1).sum(axis=0)
                       for idx in rng.integers(0, len(left), size=(2000, len(left)))])
    return dict(zip(("recall_delta", "fpr_delta"), np.quantile(totals[:, 2:] / totals[:, :2], [0.025, 0.975], axis=0).T.tolist(),
                    strict=True))


def verify_selection(study, selection, protocol, resources):
    require(len(selection["compositions"]) == len(list(product(study.config.detectors, study.config.classifiers,
                                                               study.config.anomalies))), "Composition count differs.")
    names = tuple(selection["shortlist"]["primary"])
    captured = None
    for detector in study.config.detectors:
        print(f"Verify Selection cache {detector}", flush=True)
        data = capture(study, detector, (Role.SELECTION,), [*study.config.classifiers, *study.config.anomalies],
                       resources, collect=False)[Role.SELECTION]
        for model, receipt in data["cache"].items():
            old = selection["cache"][detector][model]
            require(all(old[key] == receipt[key] for key in ("fingerprint", "count", "reference")), "Cache pin differs.")
        matching = read_artifact(study.workspace, f"{study.directory}/matching-{digest_json(detector)[:16]}.json",
                                 "composition_matching")
        require(matching["artifact_fingerprint"] == selection["diagnostics"][detector]["matching_fingerprint"]
                and matching["predictions"] == data["cache"][detector]["fingerprint"]
                and digest_json(matching["matching"]) == digest_json(data["matches"])
                and digest_json(matching["roi_geometry"]) == digest_json(data["geometry"]), "Matching differs.")
        if detector == names[0]:
            captured = data
    for entry in selection["compositions"]:
        runtime = read_artifact(study.workspace, f"{study.directory}/runtime-{digest_json(entry['composition'])[:16]}.json",
                                "composition_runtime")
        require(runtime["runtime"] == entry["runtime"] and runtime["composition"] == entry["composition"]
                and runtime["protocol_fingerprint"] == protocol["artifact_fingerprint"]
                and runtime["runtime_amendment_fingerprint"] == protocol.get("runtime_amendment_fingerprint"),
                "Runtime pin differs.")
    return captured


def run(args):
    workspace = Workspace(args.workspace)
    config = Candidates.model_validate_json(workspace.path(args.candidates).read_bytes())
    study = Study.load(workspace, config, args.study)
    resources = ResourceSettings(device=args.device, precision="fp32")

    def read(name, kind):
        return read_artifact(workspace, f"{study.directory}/{name}.json", kind)

    protocol = validated_protocol(study)
    plan = _fixed(workspace, args.output, "protocol", {
        "schema_version": 1, "kind": "inspection_policy_diagnostic_protocol", "contract": STUDY,
        "source_protocol": protocol["artifact_fingerprint"], "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }, True)
    selection = read("selection", "composition_selection")
    final = read("final", "composition_final")
    operating = read("operating-points", "composition_operating_points")
    names = tuple(selection["shortlist"]["primary"])
    require(selection["protocol_fingerprint"] == protocol["artifact_fingerprint"]
            and selection.get("runtime_amendment_fingerprint") == protocol.get("runtime_amendment_fingerprint")
            and final["selection_fingerprint"] == operating["selection_fingerprint"] == selection["artifact_fingerprint"]
            and final["operating_points_fingerprint"] == operating["artifact_fingerprint"]
            and final["candidate"] == list(names) == operating["composition"], "Step 8 study references differ.")
    selection_data = verify_selection(study, selection, protocol, resources)
    print("Verify Calibration and Policy caches", flush=True)
    reserved = capture(study, names[0], (Role.CALIBRATION, Role.POLICY), names[1:], resources, collect=False)
    cal, pins = {}, {}
    for family, name in zip(("detection", "classification", "anomaly"), names, strict=True):
        calibration = cal[name] = read(f"calibration-{family}", "calibration")
        policy = read(f"policy-{family}", "policy")
        pins[name] = {"calibration": calibration["artifact_fingerprint"], "policy": policy["artifact_fingerprint"],
                      "threshold": policy["search"]["selected"]["threshold"]}
        for role, artifact in ((Role.CALIBRATION, calibration), (Role.POLICY, policy)):
            refs = reserved[role]["cache"]
            for key, model in (("detector", names[0]), ("scored", name)):
                pin = artifact["predictions"][key]
                require(all(pin[field] == refs[model][field] for field in ("fingerprint", "count", "reference")),
                        f"Reserved cache pin differs for {role}/{name}.")
        require(calibration["artifact_fingerprint"] == final["calibrations"][name] == operating["calibrations"][name]
                and policy["calibration_fingerprint"] == calibration["artifact_fingerprint"]
                and policy["operating_fingerprint"] == operating["artifact_fingerprint"], "Derived pin differs.")
    require(operating["population"] == reserved[Role.POLICY]["scope"], "Policy population differs.")

    policy_images = list(scored_images(reserved[Role.POLICY], names, cal))
    selection_images = list(scored_images(selection_data, names, cal))
    primary = next(entry for entry in selection["compositions"] if entry["composition"] == list(names))
    diagnosis = selection["diagnostics"][names[0]]["classifiers"][names[1]]["paired"]
    anomaly_cut = selection["diagnostics"][names[0]]["anomalies"][names[2]]["diagnostic_threshold"]["selected"]["threshold"]
    raw, _ = summarize(list(scored_images(selection_data, names)), None, anomaly_cut)
    compare_legacy(raw, primary["D2"])
    baseline, group_counts = {}, {}
    for label, point in POINTS.items():
        saved = operating["search"]["points"][point]["selected"]
        c, a = saved["classifier"], saved["anomaly"]
        policy, policy_groups = summarize(policy_images, c, a)
        compare_legacy(policy, saved["metrics"])
        evaluated, selection_groups = summarize(selection_images, c, a)
        baseline[label] = {"policy": policy, "selection": evaluated, "evidence_cap": operating["search"]["points"][point]["limit"]}
        group_counts[label] = policy_groups, selection_groups
    p0 = baseline["P0"]["policy"]
    normal_count = p0["cohorts"][NORMAL]["total"]
    base_false = p0["cohorts"][NORMAL]["defective"]
    caps = {str(float(budget)): int(normal_count * budget) for budget in BUDGETS}
    caps["P0_exact"] = base_false
    c, a = p0["classifier"], p0["anomaly_review"]
    frontier = defaultdict(dict)
    for family in FAMILIES:
        candidates = search(policy_images, c, a, family, {cap - base_false for cap in caps.values()})
        reports = {}
        for label, cap in caps.items():
            if cap < base_false:
                frontier[label][family] = None
                continue
            threshold = candidates[cap - base_false]
            if threshold not in reports:
                policy, pg = summarize(policy_images, c, a, family, threshold)
                selection_result, sg = summarize(selection_images, c, a, family, threshold)
                reports[threshold] = {"policy": policy, "selection": selection_result,
                                      "paired_policy": bootstrap(group_counts["P0"][0], pg),
                                      "paired_selection": bootstrap(group_counts["P0"][1], sg)}
            frontier[label][family] = reports[threshold]
            require(reports[threshold]["policy"]["cohorts"][NORMAL]["defective"] <= cap, "Search budget exceeded.")
    result = _fixed(workspace, args.output, "diagnostics", {
        "schema_version": 1, "kind": "inspection_policy_diagnostic", "protocol": plan["artifact_fingerprint"],
        "bundle": final["bundle_id"], "roles": {"selection": selection_data["scope"],
                                                "policy": reserved[Role.POLICY]["scope"],
                                                "calibration": reserved[Role.CALIBRATION]["scope"]},
        "saved": {"selection": selection["artifact_fingerprint"], "final": final["artifact_fingerprint"],
                  "operating": operating["artifact_fingerprint"], "derived": pins},
        "raw_selection": raw, "paired_classification": diagnosis, "baselines": baseline,
        "supplier_normal_count_caps": caps, "frontier": frontier,
    }, True)
    print(result["artifact_fingerprint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
