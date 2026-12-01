"""Architecture D composition, source verification and research artifact eligibility."""

import json
from dataclasses import dataclass
from math import isfinite
from random import Random

from ..evaluation.contracts import EvaluationError, MAX_DETECTIONS
from ..evaluation.development_protocol import DevelopmentProtocol, exposure_record
from ..evaluation.prepared import (
    ModelSource, _base_record, _validate_record, model_score_contract, prediction_rows, read_artifact, read_draft,
    source_evaluation, verify_model_source,
)
from ..evaluation.prepared_calibration import apply_calibration, calibration_target, load_calibration
from ..evaluation.prepared_policy import load_policy
from ..evaluation.prepared_population import Role, Task, eligible, family, population, selection_groups
from ..models.contracts import TrainingError
from ..models.registry import DetectionModel
from ..workspace import Workspace, digest_json
from .visual_config import ArtifactReference, ModelReference, VisualConfig

# These Step 4.1 implementations produced the same independent evaluation scores.
PRIOR_SCORE_CODE = {
    "evaluation/prepared.py": {"bc983bb107ce681b0c9c1a66e31348b3b04edcb7f0390cc3a736f8c8a9163872"},
    "models/detection/prediction.py": {
        "77bfc75ff4e52844ccec4e8f11064fc7c02fafe4aa524df5459103304b615ffd",
        "f4f3349a48ff925ad334c2ceb4486db6bdddc4311acb3bf8f926306b36cfef18",
    },
}


class BindingError(EvaluationError):
    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(f"Incompatible inspection {kind}.")


def _train_and_selection(dataset, protocol, source: ModelSource) -> tuple[set[str], set[str], dict]:
    contract = source.metadata["contract"]
    development = contract.get("development")
    if development is not None and development["protocol"] != protocol.record:
        raise EvaluationError("The run uses a different development assignment.")
    rows, _ = eligible(dataset, source.task)
    selection = selection_groups(rows, source.task, contract)
    stage = contract["stage"]
    if source.task == Task.CLASSIFICATION:
        from ..models.roi.config import ClassificationConfig

        config = ClassificationConfig.model_validate_json(
            json.dumps({**contract["profile"], "initialization": "scratch"})
        )
        train = list(dataset.classification_view("train"))
        cap = config.train_cap(stage)
        if cap is not None and cap < len(train):
            train = [train[index] for index in sorted(Random(config.seed).sample(range(len(train)), cap))]
        train = [item.source for item in train]
        actual = {"objects": len(train), "fingerprint": digest_json([row.object_id for row in train])}
        expected = contract["cohorts"]["train"]
    elif source.task == Task.ANOMALY:
        from ..models.anomaly.config import AnomalyConfig
        from ..models.anomaly.data import select_cohorts

        config = AnomalyConfig.model_validate(contract["profile"])
        samples, _, actual = select_cohorts(dataset, config.normal_cohort, config.limits(stage),
                                            protocol if development else None)
        train = [item.source for item in samples]
        expected = contract["cohorts"]
    else:
        from ..models.detection.config import DetectionConfig
        from ..models.detection.data import select_cohort

        config = DetectionConfig.model_validate(contract["profile"])
        cohort = select_cohort(dataset, config.task, config.limits(stage), protocol if development else None)
        train = [item.source for row in cohort.train for item in row.targets]
        actual, expected = cohort.record(), contract["cohorts"]
        if not source.metadata.get("effective_training"):
            raise EvaluationError("Detector native training population evidence is missing.")
    train_record = exposure_record(train)
    train_groups = {row.group_id for row in train}
    if actual != expected or train_groups & selection or (development and development["train"] != train_record):
        raise EvaluationError("Cannot reproduce the run's Train and Selection exposure.")
    actual_backend = []
    if source.name == DetectionModel.RF_DETR and development:
        for epoch in source.metadata["history"]:
            observed = epoch["backend_train_exposure"]
            for field in ("objects", "source_images", "groups"):
                if not 0 < observed[field] <= train_record[field]:
                    raise EvaluationError("RF-DETR sampled exposure exceeds its verified Train population.")
            if observed["source_images"] == train_record["source_images"] and observed != train_record:
                raise EvaluationError("RF-DETR full sampled exposure differs from its verified Train population.")
            actual_backend.append(observed)
        if not actual_backend:
            raise EvaluationError("RF-DETR sampled exposure is missing.")
    auxiliary = source.metadata.get("auxiliary_exposure")
    if contract.get("auxiliary"):
        if not auxiliary or auxiliary["source_fingerprint"] != contract["auxiliary"]["sha256"]:
            raise EvaluationError("Cannot verify the auxiliary source against the run.")
        auxiliary = {key: auxiliary[key] for key in (
            "source_fingerprint", "indexed_population_fingerprint", "eligible_images", "source_independence",
        )}
        auxiliary["epoch_exposure"] = [item["effective"]["auxiliary_exposure"]
                                       for item in source.metadata["history"]]
        if not auxiliary["epoch_exposure"] or any(
            not 0 < item["unique_images"] <= min(auxiliary["eligible_images"], item["draws"])
            for item in auxiliary["epoch_exposure"]
        ):
            raise EvaluationError("Auxiliary draws differ from the indexed source bounds.")
    return train_groups, selection, {
        "train": train_record, "selection_groups": len(selection),
        "selection_group_fingerprint": digest_json(sorted(selection)),
        "protocol_identity": development["protocol"]["identity"] if development else None,
        "backend_population": contract["cohorts"], "auxiliary": auxiliary,
        "backend_train_exposure": actual_backend,
        "initialization_fingerprint": digest_json(contract["initialization"]),
    }


def _verify_pin(workspace: Workspace, pin: ArtifactReference, kind: str, expected_score: dict) -> dict:
    artifact = read_artifact(workspace, pin.reference, kind)
    if artifact["artifact_fingerprint"] != pin.sha256:
        raise EvaluationError("Derived artifact does not match its independent fingerprint pin.")
    saved = artifact["score_contract"]
    allowed = {**expected_score, "code": {
        name: old if (old := saved["code"].get(name)) in PRIOR_SCORE_CODE.get(name, ()) else fingerprint
        for name, fingerprint in expected_score["code"].items()
    }}
    if saved != allowed:
        raise EvaluationError("Derived artifact score contract differs.")
    if kind == "calibration":
        artifact = load_calibration(workspace, pin.reference, allowed)
        if artifact["artifact_fingerprint"] != pin.sha256:
            raise EvaluationError("Calibration changed during verification.")
    return artifact


def _population(workspace, artifact, dataset, source, selection, exposed, protocol, expected_model):
    report = source_evaluation(workspace, artifact)
    role = Role(artifact["role"])
    if (artifact["dataset_identity"] != dataset.identity or not artifact.get("research_only")
            or not report.get("research_only") or report["protocol"]["task"] != source.task
            or role not in (Role.CALIBRATION, Role.POLICY)
            or artifact.get("development_protocol_identity") != protocol.record["identity"]
            or artifact["model"] != report["model"]
            or {key: value for key, value in report["model"].items() if key != "reference"} != expected_model
            or report["training_run"]["run_json_sha256"] != source.run_sha256
            or report["training_run"]["development"] != source.metadata["contract"]["development"]):
        raise EvaluationError("Derived artifact source model, dataset, or protocol differs.")
    rows, _ = eligible(dataset, source.task)
    members, scope = population(rows, source.task, role, selection)
    observed = prediction_rows(workspace, report)
    expected = [(row.key(source.task), row.source.image_id, row.source.group_id) for row in members]
    groups = {item[2] for item in expected}
    actual = [(row["sample_id"], row["source_image_id"], row["group_id"]) for row in observed]
    if (not expected or expected != actual or scope != report["population"]
            or scope["checkpoint_selection_overlap_groups"] or scope["checkpoint_selection_groups_excluded"]
            or groups & exposed):
        raise EvaluationError("Derived artifact population overlaps system exposure or cannot be reproduced.")
    for member, row in zip(members, observed, strict=True):
        _validate_record(row, _base_record(dataset, member, source.task, role), source.task,
                         report["score_contract"]["capture"].get("score_floor", 0))
    return report, groups


@dataclass(frozen=True)
class ScorePolicy:
    calibration: dict | None = None
    policy: dict | None = None
    diagnostic_roi: bool = False
    predicted_roi: bool = False

    @property
    def policy_fingerprint(self) -> str | None:
        return self.policy["artifact_fingerprint"] if self.policy else None

    def values(self, inputs) -> list:
        if self.calibration is None or self.calibration["method"] == "raw":
            return inputs
        values = apply_calibration(self.calibration, inputs)
        if not all(isfinite(float(value)) for value in values.flat):
            raise EvaluationError("Calibration returned non-finite scores.")
        return values.tolist()

    def signal(self, score: float, raw_score: float, raw_threshold: float | None) -> bool | None:
        if self.policy is None:
            return None if raw_threshold is None else raw_score >= raw_threshold
        if self.diagnostic_roi:
            return None
        return self.policy_signal(score)

    def policy_signal(self, score: float) -> bool | None:
        if self.policy is None:
            return None
        selected = self.policy["search"]["selected"]
        return None if selected["decision"] == "accept_none" else score >= selected["threshold"]

    def record(self) -> dict:
        method = self.calibration["method"] if self.calibration else None
        return {
            "calibration_fingerprint": self.calibration["artifact_fingerprint"] if self.calibration else None,
            "calibration_status": ("missing" if method is None else "supplied_roi_diagnostic"
                                   if self.diagnostic_roi else "raw" if method == "raw" else "applied"),
            "method": method,
            "target": self.calibration["target"] if self.calibration else None,
            "policy_fingerprint": self.policy_fingerprint,
            "policy_selection": self.policy["search"]["selected"] if self.policy else None,
            "policy_status": ("missing" if self.policy is None else "supplied_roi_diagnostic"
                              if self.diagnostic_roi else "applied"),
            "artifact_input_contract": ("detector_generated_roi" if self.predicted_roi else
                                        "supplied_ground_truth_roi" if self.diagnostic_roi else
                                        "original_image" if self.calibration or self.policy else None),
        }


def _binding(workspace, config, reference, source, dataset, protocol, selection, exposed, detector=None, verified_reads=None):
    _, expected = model_score_contract(source, reference.run, config.fusion.detection_raw_floor)
    if reference.calibration:
        artifact = read_artifact(workspace, reference.calibration.reference, "calibration")
        if artifact.get("input_contract") == "detector_generated_roi":
            from ..evaluation.roi_binding import verify_link

            return verify_link(workspace, config, reference, source, detector, dataset, exposed, expected,
                               {} if verified_reads is None else verified_reads)
    calibration = policy = None
    calibration_groups = policy_groups = set()
    diagnostic_roi = family(source.task) != "detection" and bool(reference.calibration or reference.policy)
    if diagnostic_roi and not config.allow_supplied_roi_diagnostics:
        raise EvaluationError("Supplied ROI calibration and policy require explicit predicted ROI diagnostic opt-in.")
    if reference.calibration:
        calibration = _verify_pin(workspace, reference.calibration, "calibration", expected)
        report, calibration_groups = _population(workspace, calibration, dataset, source, selection, exposed,
                                                  protocol, expected["model"])
        method, params, target = calibration["method"], calibration["parameters"], calibration["target"]
        if target != calibration_target(report, method):
            raise EvaluationError("Calibration target differs from the verified source.")
        if method == "temperature" and not params["temperature"] > 0:
            raise EvaluationError("Invalid calibration temperature.")
        if method == "logistic" and not (params["scale"] > 0 and params["slope"] >= 0):
            raise EvaluationError("Invalid calibration scale or score direction.")
        if method == "logistic" and not all(isfinite(params[key]) for key in ("intercept", "center", "scale", "slope")):
            raise EvaluationError("Invalid logistic calibration parameters.")
        if method == "normal-quantile":
            scores = params["sorted_normal_scores"]
            if not scores or sorted(scores) != scores or not all(map(isfinite, scores)):
                raise EvaluationError("Invalid normal quantile contract.")
        if family(source.task) == "detection" and target["candidate_cap"]["max_per_image_class"] != MAX_DETECTIONS:
            raise EvaluationError("Detection calibration matching contract differs.")
    if reference.policy:
        policy = _verify_pin(workspace, reference.policy, "policy", expected)
        policy = load_policy(workspace, reference.policy.reference, policy["score_contract"],
                             calibration_fingerprint=calibration["artifact_fingerprint"] if calibration else None)
        if policy["artifact_fingerprint"] != reference.policy.sha256:
            raise EvaluationError("Policy changed during verification.")
        report, policy_groups = _population(workspace, policy, dataset, source, selection, exposed,
                                             protocol, expected["model"])
        search = policy["search"]
        selected = search["selected"]
        if (policy["score_method"] != (calibration["method"] if calibration else "raw")
                or search["status"] != "selected" or not selected
                or selected["decision"] not in ("accept_none", "score_gte_threshold")
                or (selected["decision"] == "accept_none") != (selected["threshold"] is None)):
            raise EvaluationError("Operating policy is infeasible or has an incompatible threshold contract.")
        threshold = selected["threshold"]
        bounded = source.task != Task.ANOMALY or policy["score_method"] != "raw"
        if threshold is not None and (not isfinite(threshold) or (bounded and not 0 <= threshold <= 1)):
            raise EvaluationError("Operating policy threshold is outside its score range.")
        if family(source.task) == "detection" and (
            policy["definition"]["matching"] != report["metrics"]["matching"]
            or (calibration and calibration["target"]["iou"] != report["profile"]["match_iou"])
        ):
            raise EvaluationError("Detection operating policy matching contract differs.")
        if source.task in (Task.CLASSIFICATION, Task.ANOMALY):
            expected_score = "1 - P(normal)" if source.task == Task.CLASSIFICATION else "higher anomaly score indicates defect"
            if policy["definition"]["score"] != expected_score:
                raise EvaluationError("Object operating policy score definition differs.")
    return ScorePolicy(calibration, policy, diagnostic_roi), calibration_groups, policy_groups


def verify_composition(workspace: Workspace, config: VisualConfig):
    dataset = read_draft(workspace, config.draft, config.dataset_identity)
    protocol = DevelopmentProtocol.build(dataset)
    if config.development_protocol_identity and config.development_protocol_identity != protocol.record["identity"]:
        raise EvaluationError("Composition Development Protocol identity differs.")
    references: tuple[ModelReference, ...] = (config.detector, config.classifier, config.anomaly)
    sources, details, selections = {}, {}, {}
    train_union, selection_union = set(), set()
    for reference, task in zip(references, (Task(config.detector.task), Task.CLASSIFICATION, Task.ANOMALY), strict=True):
        source = verify_model_source(workspace, reference.run, dataset.identity, reference.sha256, reference.checkpoint)
        if source.task != task:
            raise EvaluationError("The selected run has the wrong model family or detection task.")
        key = family(task)
        train, selection, details[key] = _train_and_selection(dataset, protocol, source)
        sources[key], selections[key] = source, selection
        train_union.update(train)
        selection_union.update(selection)
    shared = all(item["protocol_identity"] == protocol.record["identity"] for item in details.values())
    # Auxiliary membership is recorded, but exact-byte checks cannot prove group independence.
    auxiliary_unverified = any(item["auxiliary"] is not None for item in details.values())
    if any(ref.calibration or ref.policy for ref in references) and (
            not shared or auxiliary_unverified or config.development_protocol_identity is None):
        raise EvaluationError("Derived scores require a pinned shared protocol and reproducible system exposure.")
    if config.eligibility == "deployment":
        raise TrainingError("This composition uses research-only verification and lacks deployment eligibility.")
    bindings, verified_reads = {}, {}
    calibrations, policies = set(), set()

    def group_record(groups):
        return {"groups": len(groups), "fingerprint": digest_json(sorted(groups))}

    for key, reference in zip(sources, references, strict=True):
        try:
            binding, cal, policy = _binding(workspace, config, reference, sources[key], dataset, protocol,
                                            selections[key], train_union | selection_union, sources["detection"],
                                            verified_reads)
        except (EvaluationError, KeyError, ValueError, TypeError, OSError, AttributeError):
            if reference.calibration or reference.policy:
                kind = ("calibration_or_policy" if reference.calibration and reference.policy else
                        "calibration" if reference.calibration else "policy")
                raise BindingError(kind) from None
            raise
        bindings[key] = binding
        details[key]["calibration"] = group_record(cal)
        details[key]["policy"] = group_record(policy)
        calibrations.update(cal)
        policies.update(policy)
    if calibrations & policies:
        raise EvaluationError("Calibration and Policy exposure overlap across the composition.")

    return sources, bindings, {
        "dataset_identity": dataset.identity, "development_protocol": protocol.record if shared else None,
        "architecture": "D2", "models": details, "shared_protocol_verified": shared,
        "train_union": group_record(train_union), "selection_union": group_record(selection_union),
        "calibration_union": group_record(calibrations), "policy_union": group_record(policies),
        "auxiliary_independence": "unverified" if auxiliary_unverified else "no_auxiliary_declared",
        "independent_system_evaluation": False, "deployment_eligible": False,
    }
