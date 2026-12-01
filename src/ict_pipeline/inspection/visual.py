"""Sequential multi-model inspection of original RGB images."""

from dataclasses import asdict, dataclass, field
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter

from pydantic import TypeAdapter, ValidationError

from ..config.settings import ResourceSettings
from ..data.model import DataError
from ..data.prepared_dataset import CLASSIFICATION_CLASSES
from ..evaluation.contracts import EvaluationError, MAX_DETECTIONS
from ..evaluation.metrics import box_iou
from ..evaluation.prepared import ANOMALY_SCORE_DETAILS, DETECTOR_CAPTURE, _budget, _code_files, _runtime, sha256
from ..evaluation.prepared_population import Task, class_order
from ..models.contracts import TrainingError
from ..workspace import Workspace, digest_json
from .contracts import Identifier, MAX_IMAGE_PIXELS, VisualError
from .service import ImageError, decode_image, read_image_bytes
from .visual_artifacts import BindingError, ScorePolicy, verify_composition
from .visual_config import VisualConfig
from .visual_geometry import check_map, clip_box, coverage, extract_roi, roi_map

IDENTIFIER = TypeAdapter(Identifier)


def verify_visual_composition(workspace: Workspace, config: VisualConfig):
    try:
        return verify_composition(workspace, config)
    except BindingError as exc:
        raise VisualError(exc.kind + "_incompatible", "artifact_verification") from None
    except (TrainingError, EvaluationError, DataError, ImportError, OSError, ValueError, TypeError, KeyError) as exc:
        message = str(exc).casefold()
        code = "incompatible_composition"
        if "fingerprint" in message or "sha-256" in message:
            code = "artifact_fingerprint_mismatch"
        if isinstance(exc, FileNotFoundError) or "checkpoint is missing" in message:
            code = "artifact_missing"
        if config.eligibility == "deployment" and "deployment eligibility" in message:
            code = "deployment_ineligible"
        raise VisualError(code, "artifact_verification") from None


def _failure(stage: str, error: Exception, code: str) -> dict:
    # Exception text is used only for classifying failures from libraries and shared verifiers.
    message = str(error).casefold()
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError" or "out of memory" in message:
        code = "resource_exhaustion"
    return {"stage": stage, "code": code}


def decide(*, detector, classification, anomaly, failures, missing, conflict_policy, policies,
           classifier_normal=False) -> dict:
    """A positive known-defect signal survives missing or negative anomaly evidence."""
    known = [value for value in (detector, classification) if value and value != "other_defect"]
    unknown = anomaly is True and not known
    supporting = (["detector:" + detector] if detector else []) + (
        ["classifier:" + classification] if classification else []) + (
        ["anomaly_above_threshold"] if anomaly is True else [])
    conflicting = ["known_defect_types_disagree"] if len(set(known)) > 1 else []
    if detector and classifier_normal:
        conflicting.append("detector_defect_classifier_normal")
    if unknown and classifier_normal:
        conflicting.append("anomaly_above_threshold_classifier_normal")
    if conflicting and known:
        state, rule = conflict_policy, "conflicting_known_defects"
    elif known:
        state, rule = "defective", "known_defect"
    elif detector == "other_defect":
        state, rule = "review_required", "detector_other_defect"
    elif unknown:
        state, rule = "review_required", "unknown_anomaly"
    elif failures:
        state, rule = "inference_failed", "required_model_failed"
    elif missing:
        state, rule = "review_required", "missing_evidence"
    else:
        state, rule = "normal", "normal_conditions_satisfied"
    return {
        "state": state, "rule": rule, "defect_type": known[0] if len(set(known)) == 1 else None,
        "unknown_anomaly": unknown, "detector_other_defect": detector == "other_defect",
        "unseen_defect_verified": False, "supporting_evidence": supporting, "conflicting_evidence": conflicting,
        "missing_evidence": missing, "policies": policies,
    }


def aggregate(objects, failures, coverage_status, quality, domain, *, detector_completed) -> tuple[str, list[str]]:
    states = [item["decision"]["state"] for item in objects]
    reasons = []
    if not detector_completed:
        return "inference_failed", ["detector_failed"]
    if not objects:
        reasons.append("no_valid_rois")
    if failures:
        reasons.append("partial_failure" if any(item["classification"] or item["anomaly"] for item in objects)
                       else "inference_failures")
    if any(item["decision"]["unknown_anomaly"] for item in objects):
        reasons.append("unknown_anomaly")
    if coverage_status != "supported":
        reasons.append("coverage_" + coverage_status)
    for label, value in (("quality", quality), ("domain", domain)):
        if value != "supported":
            reasons.append(label + "_" + value)
    if "defective" in states:
        return "defective", ["defective_object", *reasons]
    if failures and (not states or all(state == "inference_failed" for state in states)):
        return "inference_failed", reasons
    if reasons or any(state != "normal" for state in states):
        return "review_required", reasons + (["object_review_required"] if "review_required" in states else [])
    return "normal", ["normal_conditions_satisfied"]


@dataclass
class VisualResult:
    record: dict
    pixels: object | None = None
    maps: dict = field(default_factory=dict, repr=False)
    map_pixels: int = 0


@dataclass(frozen=True)
class VisualInspector:
    config: VisualConfig
    resources: ResourceSettings
    predictors: dict
    bindings: dict[str, ScorePolicy]
    provenance: dict

    @classmethod
    def load(cls, workspace: Workspace, config: VisualConfig, resources: ResourceSettings):
        started = perf_counter()
        return cls.from_verified(config, resources, verify_visual_composition(workspace, config), started=started)

    @classmethod
    def from_verified(cls, config: VisualConfig, resources: ResourceSettings, verified, *, started: float):
        if (resources.batch_size != 1 or resources.workers != 0 or resources.gradient_accumulation != 1
                or resources.precision not in ("auto", "fp32")):
            raise VisualError("unsupported_runtime", "configuration")
        sources, bindings, exposure = verified
        predictors, models = {}, {}
        # Torch RNG, Python RNG and NumPy RNG are restored for sequential consumers.
        from ..models.anomaly.adapter import isolated_seed

        for key, source in sources.items():
            try:
                runtime = _runtime(source.name, resources)
            except (TrainingError, EvaluationError, ImportError, RuntimeError, ValueError):
                raise VisualError("unsupported_runtime", key) from None
            try:
                _budget(resources, runtime["device"], started)
            except EvaluationError:
                raise VisualError("resource_exhaustion", key) from None
            options = {"checkpoint": source.checkpoint} if source.task != Task.ANOMALY else {}
            if key == "detection":
                options["expected_task"] = config.detector.task
            try:
                with isolated_seed(0, runtime["device"]):
                    predictors[key] = source.factory.load_predictor(
                        source.run, device=runtime["device"], expected_sha256=source.checkpoint_record["sha256"],
                        **options,
                    )
                if sha256(Workspace(source.run).path("run.json").read_bytes()) != source.run_sha256:
                    raise VisualError("run_changed", key)
            except VisualError:
                raise
            except Exception as exc:
                raise VisualError(_failure(key, exc, "model_initialization_failed")["code"], key) from None
            try:
                _budget(resources, runtime["device"], started)
            except EvaluationError:
                raise VisualError("resource_exhaustion", key) from None
            models[key] = {
                "id": str(source.name), "task": source.task, "class_order": class_order(source.task),
                "run_id": source.run.name, "run_json_sha256": source.run_sha256, "checkpoint": source.checkpoint,
                "checkpoint_sha256": source.checkpoint_record["sha256"],
                "contract_fingerprint": source.metadata["contract_fingerprint"], "runtime": runtime,
                "preprocessing": source.metadata["contract"]["preprocessing"], **bindings[key].record(),
            }
            if key == "anomaly":
                models[key]["score_contract"] = ANOMALY_SCORE_DETAILS[source.name]
        provenance = {
            "composition_fingerprint": digest_json(config.model_dump(mode="json")),
            "resources": resources.model_dump(), "exposure": exposure, "models": models,
            "input_contract": {"detection": "original_image", "classification": "predicted_roi", "anomaly": "predicted_roi"},
            "fusion": config.fusion.model_dump(), "profile": config.profile.model_dump(),
            "code": _code_files(f"inspection/{module}.py" for module in (
                "visual", "visual_artifacts", "visual_config", "visual_geometry",
            )),
        }
        return cls(config, resources, predictors, bindings, provenance)

    def inspect(self, image: Path | bytes, request_id: str, *, domain: str | None = None,
                heatmaps: bool = False, max_dimension: int = MAX_IMAGE_PIXELS,
                detailed_input_errors: bool = False) -> VisualResult:
        started = perf_counter()
        result = {
            "schema_version": 1, "request_id": None, "source": None, "state": "inference_failed",
            "execution": "failed", "failures": [], "objects": [], "rejected_candidates": [],
            "quality": "failed", "domain": "unknown", "coverage": {"status": "unknown"},
            "research_only": True, "deployment_eligible": False, "provenance": self.provenance,
            "research_normal_candidate": False,
        }
        try:
            result["request_id"] = IDENTIFIER.validate_python(request_id, strict=True)
            if domain is not None:
                try:
                    IDENTIFIER.validate_python(domain, strict=True)
                except ValidationError:
                    result["domain"] = "failed"
                    return self._failed(result, "input", "invalid_domain")
        except ValidationError:
            return self._failed(result, "input", "invalid_request")
        profile = self.config.profile
        try:
            data = read_image_bytes(image, profile.max_bytes) if isinstance(image, Path) else image
            if not isinstance(data, bytes) or len(data) > profile.max_bytes:
                return self._failed(result, "input", "invalid_image")
            source, pixels = decode_image(data, max_pixels=profile.max_pixels, inspection_rgb=True,
                                          max_width=max_dimension, max_height=max_dimension,
                                          detailed_errors=detailed_input_errors)
        except ImageError as exc:
            return self._failed(result, "input", str(exc))
        except Exception as exc:
            return self._failed(result, **_failure("input", exc, "invalid_image"))
        result["source"] = source.model_dump()
        if profile.min_width is not None or profile.min_height is not None:
            result["quality"] = ("supported" if pixels.width >= (profile.min_width or 1)
                                 and pixels.height >= (profile.min_height or 1) else "unsupported")
        else:
            result["quality"] = "unknown"
        if profile.accepted_domains and domain is not None:
            result["domain"] = "supported" if domain in profile.accepted_domains else "unsupported"
            result["domain_evidence"] = "request_declared_domain"
        return self._inspect_pixels(result, pixels, source.sha256, started, heatmaps)

    @staticmethod
    def _failed(result, stage, code):
        result["failures"].append({"stage": stage, "code": code})
        result["reasons"] = [code]
        return VisualResult(result)

    def _check_budget(self, name, started):
        try:
            _budget(self.resources, self.predictors[name].device, started)
        except EvaluationError:
            raise VisualError("resource_exhaustion", name) from None

    def _inspect_pixels(self, result, pixels, image_sha, started, heatmaps):
        config, output = self.config, VisualResult(result, pixels if heatmaps else None)
        policy = config.fusion
        detector = self.predictors["detection"]
        try:
            self._check_budget("detection", started)
            rows, transform = detector.capture(pixels, result["request_id"], score_floor=policy.detection_raw_floor)
            self._check_budget("detection", started)
            if transform.original_size != pixels.size or detector.config.task != config.detector.task:
                raise ValueError("detector result contract")
        except VisualError as exc:
            return self._failed(result, exc.stage, exc.code)
        except Exception as exc:
            return self._failed(result, **_failure("detection", exc, "detector_execution_failed"))
        result["detector"] = {
            "model_id": str(detector.name), "task": config.detector.task, "coordinate_transform": asdict(transform),
            "native_candidates": len(rows), "raw_score_floor": policy.detection_raw_floor, "max_rois": policy.max_rois,
        }
        candidates = []
        evaluation_candidates = []
        captured = self.bindings["detection"]
        classes = class_order(Task(config.detector.task))
        for index, row in enumerate(rows):
            try:
                box, category, score = row
                if (not isfinite(score) or not 0 <= score <= 1 or not 0 <= category < len(classes)
                        or int(category) != category):
                    raise ValueError("invalid_detection")
                if score < policy.detection_raw_floor:
                    continue
                clip_box(box, pixels.size)
                evaluation_candidates.append((index, int(category), float(score)))
                if policy.roi_raw_floor is not None and score < policy.roi_raw_floor:
                    continue
                roi = extract_roi(box, pixels.size, result["request_id"], image_sha,
                                  config.detector.sha256, index, policy)
            except (TypeError, ValueError, OverflowError) as exc:
                code = str(exc) if str(exc) in ("invalid_box", "out_of_bounds_box", "roi_too_small") else "invalid_detection"
                entry = {"stage": "roi_extraction", "code": code, "candidate_index": index}
                result["rejected_candidates"].append(entry)
                result["failures"].append(entry)
                continue
            candidates.append((roi, int(category), float(score)))
        candidates.sort(key=lambda item: (-item[2], item[0].candidate_index))
        class_counts, eligible_indices = {}, set()
        ranked = sorted(evaluation_candidates, key=lambda item: (-item[2], item[0]))
        localization_indices = {index for index, _, _ in ranked[:MAX_DETECTIONS]}
        for index, category, _ in ranked:
            class_counts[category] = class_counts.get(category, 0) + 1
            if class_counts[category] <= MAX_DETECTIONS:
                eligible_indices.add(index)
        for roi, category, raw in candidates[:policy.max_rois]:
            result["objects"].append(self._object(
                output, pixels, roi, category, classes[category], raw, captured,
                roi.candidate_index in eligible_indices, roi.candidate_index in localization_indices, started, heatmaps,
            ))
        skipped = candidates[policy.max_rois:]
        capped = bool(skipped)
        result["detector"]["unprocessed_candidates"] = [
            {"candidate_index": roi.candidate_index, "original_box": roi.original_box,
             "validated_box": roi.validated_box, "class_id": category, "class_name": classes[category],
             "raw_score": score}
            for roi, category, score in skipped
        ]
        result["detector"]["roi_limit_reached"] = capped
        native_cap = len(rows) >= DETECTOR_CAPTURE[detector.name]["max_per_image"]
        result["detector"]["native_cap_reached"] = native_cap
        # The supported backends cap candidates by score. A retained tail below
        # the configured ROI floor cannot have displaced a qualifying ROI.
        native_roi_cap = native_cap and (
            policy.roi_raw_floor is None or not ranked or ranked[-1][2] >= policy.roi_raw_floor
        )
        if policy.roi_raw_floor is not None:
            result["detector"]["native_cap_affects_roi"] = native_roi_cap
        if capped or native_roi_cap:
            result["failures"].append({"stage": "detection", "code": "candidate_limit_reached"})
        result["coverage"] = coverage(config.profile, pixels.size, result["objects"])
        if result["failures"] and result["coverage"]["status"] == "supported":
            result["coverage"]["status"] = "failed"
        result["state"], result["reasons"] = aggregate(
            result["objects"], result["failures"], result["coverage"]["status"], result["quality"], result["domain"],
            detector_completed=True,
        )
        if not rows:
            result["reasons"].insert(0, "no_detections")
        result["research_normal_candidate"] = bool(result["objects"]) and not result["failures"] and all(
            item["research_normal_candidate"] for item in result["objects"]
        )
        result["execution"] = ("complete" if not result["failures"] else "incomplete"
                               if result["state"] != "inference_failed" else "failed")
        return output

    def _object(self, output, pixels, roi, category, label, raw, detection, within_contract,
                within_localization_cap, started, heatmaps):
        result = output.record
        policy = self.config.fusion
        failures = []
        coordinates = asdict(roi)
        evidence = {
            "model_id": result["detector"]["model_id"], "class_id": category, "class_name": label,
            "raw_score": raw, "calibrated_score": None, "localization_signal": None, "defect_signal": None,
        }
        entry = {
            "roi": coordinates, "detector": evidence, "classification": None, "anomaly": None,
            "failures": failures, "overlapping_rois": [
                old["roi"]["roi_id"] for old in result["objects"]
                if box_iou(old["roi"]["validated_box"], roi.validated_box) >= policy.overlap_iou
            ],
        }
        known_detector = known_classifier = anomaly = None
        try:
            if within_contract or (detection.calibration is None and detection.policy is None):
                score = detection.values([raw])[0]
                if detection.calibration and detection.calibration["method"] != "raw":
                    evidence["calibrated_score"] = score
                if within_localization_cap:
                    evidence["localization_signal"] = detection.signal(score, raw, None)
                if self.config.detector.task == Task.DEFECT:
                    evidence["defect_signal"] = detection.signal(score, raw, policy.detection_defect_raw_threshold)
                    if evidence["defect_signal"] and label != "normal":
                        known_detector = label
        except Exception as exc:
            failures.append(_failure("detection_calibration", exc, "calibration_application_failed"))
        try:
            crop = pixels.crop(roi.crop_bounds)
        except Exception as exc:
            failures.append(_failure("roi_extraction", exc, "roi_extraction_failed"))
        else:
            for key, method in (("classification", self._classify), ("anomaly", self._anomaly)):
                try:
                    self._check_budget(key, started)
                    record = method(crop, roi, output if heatmaps else None)
                    entry[key] = record
                    failures.extend(record.get("failures", ()))
                    self._check_budget(key, started)
                except VisualError as exc:
                    failures.append({"stage": exc.stage, "code": exc.code})
                except Exception as exc:
                    failures.append(_failure(key, exc, key + "_execution_failed"))
            if entry["classification"] and entry["classification"]["defect_signal"]:
                candidate = entry["classification"]["predicted_class"]
                known_classifier = candidate if candidate != "normal" else None
            if entry["anomaly"]:
                anomaly = entry["anomaly"]["anomaly_signal"]
        missing = [key for key in ("classification", "anomaly") if entry[key] is None]
        if evidence["localization_signal"] is not True:
            missing.append("detector_localization_policy")
        if self.config.detector.task == Task.DEFECT and evidence["defect_signal"] is None:
            missing.append("detector_defect_policy")
        for key, status in (("quality", result["quality"]), ("domain", result["domain"])):
            if status != "supported":
                missing.append(key + "_" + status)
        for key, binding in self.bindings.items():
            if binding.calibration is None or binding.calibration["method"] == "raw":
                missing.append(key + "_calibration")
            if binding.diagnostic_roi:
                missing.append(key + "_predicted_roi_eligibility")
            if binding.policy is None:
                missing.append(key + "_policy")
        classifier_normal = bool(entry["classification"] and entry["classification"]["predicted_class"] == "normal"
                                 and entry["classification"]["defect_signal"] is False)
        if not classifier_normal and not known_classifier:
            missing.append("classifier_normal_evidence")
        if anomaly is None:
            missing.append("anomaly_operating_evidence")
        entry["research_normal_candidate"] = bool(
            not failures and not known_detector and classifier_normal and anomaly is False
        )
        entry["decision"] = decide(
            detector=known_detector, classification=known_classifier, anomaly=anomaly, failures=failures,
            missing=missing, conflict_policy=policy.conflict,
            policies={key: value.policy_fingerprint for key, value in self.bindings.items()},
            classifier_normal=classifier_normal,
        )
        result["failures"].extend({**item, "roi_id": roi.roi_id} for item in failures)
        return entry

    def _classify(self, crop, roi, _output):
        predictor, binding = self.predictors["classification"], self.bindings["classification"]
        prediction = predictor.predict(crop, roi.roi_id)
        if (prediction.roi_id != roi.roi_id or prediction.model_id != predictor.model_id
                or prediction.class_order != CLASSIFICATION_CLASSES
                or len(prediction.logits) != len(CLASSIFICATION_CLASSES)
                or len(prediction.class_scores) != len(CLASSIFICATION_CLASSES)
                or not all(map(isfinite, prediction.logits))
                or not all(0 <= value <= 1 for value in prediction.class_scores)
                or not isclose(sum(prediction.class_scores), 1, abs_tol=1e-5)):
            raise ValueError("Invalid classification result.")
        record = asdict(prediction)
        raw_defect = 1 - prediction.class_scores[0]
        calibrated, failures = _calibrate(binding, [prediction.logits], "classification")
        score = raw_defect if calibrated is None else 1 - calibrated[0]
        return {
            **record, "predicted_class": CLASSIFICATION_CLASSES[
                max(range(len(prediction.class_scores)), key=prediction.class_scores.__getitem__)
            ],
            "raw_defect_score": raw_defect, "calibrated_class_scores": calibrated,
            "calibrated_defect_score": None if calibrated is None else score,
            "diagnostic_policy_signal": binding.policy_signal(score) if binding.diagnostic_roi and not failures else None,
            "defect_signal": None if failures else binding.signal(
                score, raw_defect, self.config.fusion.classification_defect_raw_threshold,
            ),
            "failures": failures,
        }

    def _anomaly(self, crop, roi, output):
        predictor, binding = self.predictors["anomaly"], self.bindings["anomaly"]
        prediction = predictor.predict(crop, roi.roi_id)
        if (prediction.roi_id != roi.roi_id or prediction.model_id != predictor.model_id
                or prediction.transform.original_size != crop.size or not isfinite(prediction.raw_score)):
            raise ValueError("Invalid anomaly result.")
        raw = prediction.raw_score
        check_map(prediction)
        method = binding.calibration["method"] if binding.calibration else None
        calibrated, failures = _calibrate(binding, [raw], "anomaly")
        score = raw if calibrated is None else calibrated
        record = {
            "roi_id": roi.roi_id, "model_id": str(prediction.model_id), "raw_score": raw,
            "calibrated_score": calibrated if method == "logistic" else None,
            "normal_quantile": calibrated if method == "normal-quantile" else None,
            "coordinate_transform": asdict(prediction.transform), "map_size": prediction.map_size,
            "diagnostic_policy_signal": binding.policy_signal(score) if binding.diagnostic_roi and not failures else None,
            "anomaly_signal": None if failures else binding.signal(
                score, raw, self.config.fusion.anomaly_raw_threshold,
            ),
            "failures": failures,
        }
        if output is not None:
            map_width, map_height = prediction.map_size
            count = map_width * map_height + crop.width * crop.height
            if output.map_pixels + count > self.config.profile.max_heatmap_pixels:
                failures.append({"stage": "heatmap", "code": "resource_exhaustion"})
            else:
                try:
                    output.maps[roi.roi_id] = (prediction.raw_map.numpy(), roi_map(prediction).numpy(), roi.crop_bounds)
                    output.map_pixels += count
                except Exception as exc:
                    failures.append(_failure("heatmap", exc, "heatmap_projection_failed"))
        return record


def _calibrate(binding, inputs, family):
    if binding.calibration is None or binding.calibration["method"] == "raw":
        return None, []
    try:
        return binding.values(inputs)[0], []
    except Exception as exc:
        return None, [_failure(family + "_calibration", exc, "calibration_application_failed")]
