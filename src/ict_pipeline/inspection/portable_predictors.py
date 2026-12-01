"""Construct portable predictors from pinned inference projections and tensor-only states."""

import hashlib
import json
import platform
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import perf_counter

from ..evaluation.prepared import ANOMALY_SCORE_DETAILS, DETECTOR_CAPTURE, _budget, _runtime
from ..evaluation.prepared_calibration import METHODS
from ..evaluation.prepared_population import Task, class_order
from ..models.registry import REGISTRY, AnomalyModel, ClassificationModel, DetectionModel, resolve_torch_device
from ..workspace import Workspace
from .portable import MODELS, PortableError, RuntimeProfile, read_small, verify_portable
from .visual import VisualInspector
from .visual_artifacts import ScorePolicy

MODEL_NAMES = (DetectionModel.RF_DETR, ClassificationModel.CONVNEXT, AnomalyModel.PATCHCORE)


def runtime_profile(device: str) -> RuntimeProfile:
    import torch
    import torchvision

    resolved = resolve_torch_device(torch, device, ("cpu", "cuda"))
    cuda = resolved.startswith("cuda:")
    libraries = {name: release for model in MODEL_NAMES for name, release in REGISTRY[model].versions().items()}
    libraries.update({name: version(name) for name in ("scipy", "pytorch-lightning")})
    if torch.__version__ != libraries["torch"] or torchvision.__version__ != libraries["torchvision"]:
        raise PortableError("portable_runtime_build_mismatch")
    profile = RuntimeProfile(
        system=platform.system(), machine=platform.machine(), python=platform.python_version(),
        device="cuda" if cuda else "cpu", libraries=libraries, cuda_build=torch.version.cuda,
        cuda_name=torch.cuda.get_device_name(resolved) if cuda else None,
        cuda_capability=torch.cuda.get_device_capability(resolved) if cuda else None,
    )
    boxes = torch.tensor([[0., 0., 2., 2.]], device=resolved)
    scores = torch.ones(1, device=resolved)
    feature = torch.ones((1, 1, 3, 3), device=resolved)
    rois = torch.cat((torch.zeros_like(scores[:, None]), boxes), dim=1)
    if (torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]
            or torchvision.ops.roi_align(feature, rois, (1, 1)).item() != 1):
        raise PortableError("portable_compiled_operator_failed")
    return profile


def _binding(family: str, component: dict, projection: dict) -> ScorePolicy:
    calibration = projection["calibration"]
    policy = projection["policy"]
    selected = policy["selected"]
    method, params = calibration["method"], calibration["parameters"]
    threshold = selected["threshold"]
    bounded = family != "anomaly" or method != "raw"
    if (calibration["artifact_fingerprint"] != component["calibration_fingerprint"]
            or policy["artifact_fingerprint"] != component["policy_fingerprint"]
            or policy["calibration_fingerprint"] != calibration["artifact_fingerprint"]
            or calibration["target"] != component["target"] or method != component["method"]
            or method not in METHODS[family]
            or selected != component["policy_selection"]
            or selected["decision"] not in ("accept_none", "score_gte_threshold")
            or (selected["decision"] == "accept_none") != (threshold is None)
            or (threshold is not None and (not isfinite(threshold) or bounded and not 0 <= threshold <= 1))
            or projection["predicted_roi"] is not (component["artifact_input_contract"] == "detector_generated_roi")
            or (family != "detection" and not projection["predicted_roi"])):
        raise ValueError("Incompatible portable calibration or operating policy.")
    if (method == "temperature" and (not isfinite(params["temperature"]) or params["temperature"] <= 0)
            or method == "logistic" and (not all(isfinite(params[key]) for key in
                                               ("intercept", "center", "scale", "slope"))
                                         or params["scale"] <= 0 or params["slope"] < 0)):
        raise ValueError("Invalid portable calibration parameters.")
    if method == "normal-quantile":
        scores = params["sorted_normal_scores"]
        if not scores or sorted(scores) != scores or not all(map(isfinite, scores)):
            raise ValueError("Invalid portable calibration scores.")
    return ScorePolicy({**calibration, "score_contract": component["score_contract"]},
                       {**policy, "search": {"selected": selected}}, predicted_roi=projection["predicted_roi"])


def _build_detector(name, projection, state, device, checkpoint_sha256):
    from ..models.detection.config import DetectionConfig
    from ..models.detection.prediction import Predictor

    backend = REGISTRY[name]
    config = DetectionConfig.model_validate(projection["profile"]).resolved(name)
    adapter = backend.load()
    if (config.task != projection["task"] or list(config.classes) != projection["class_order"]
            or projection["model"]["architecture"] != backend.architecture.format(scale=config.scale)
            or projection["preprocessing"] != adapter.preprocessing(config)):
        raise ValueError("Incompatible portable detection architecture.")
    model = adapter.build(config, device)
    adapter.state_model(model).load_state_dict(state, strict=True)
    return Predictor(adapter, model, name, config, device, checkpoint_sha256)


def _build_classifier(name, projection, state, device, checkpoint_sha256):
    from ..models.roi.checkpoint import model_record
    from ..models.roi.config import ClassificationConfig
    from ..models.roi.prediction import Predictor

    backend = REGISTRY[name]
    config = ClassificationConfig.model_validate_json(json.dumps({**projection["profile"], "initialization": "scratch"}))
    if projection["model"] != model_record(name, backend, backend.versions()):
        raise ValueError("Incompatible portable classification architecture.")
    classifier, preprocessing = backend.load().build(backend, config)
    if projection["preprocessing"] != preprocessing.record():
        raise ValueError("Incompatible portable classification preprocessing.")
    classifier.model.load_state_dict(state, strict=True)
    return Predictor(classifier.model.to(device).eval(), name, preprocessing, device, checkpoint_sha256)


def _build_anomaly(name, projection, state, device, _checkpoint_sha256):
    from ..models.anomaly.adapter import isolated_seed
    from ..models.anomaly.config import AnomalyConfig, encoder_id
    from ..models.anomaly.prediction import Predictor

    backend = REGISTRY[name]
    config = AnomalyConfig.model_validate(projection["profile"]).resolved(name)
    adapter = backend.load()
    encoder = encoder_id(name, config)
    preprocessing = adapter.preprocessing(config)
    if (projection["model"]["encoder"] != encoder
            or projection["model"]["architecture"] != backend.architecture
            or projection["preprocessing"] != preprocessing.record()
            or projection["model_settings"] != adapter.settings(config)):
        raise ValueError("Incompatible portable anomaly architecture.")
    bank = state["memory_bank"]
    if bank.ndim != 2 or min(bank.shape) < 1 or bank.shape[0] < config.neighbors:
        raise ValueError("The portable PatchCore memory bank is missing or invalid.")
    with isolated_seed(config.seed, device):
        module = adapter.build(config, encoder, saved=state).to(device)
    return Predictor(name, adapter, module, preprocessing, device)


def load_portable(root: Path, resources, expected_id: str | None):
    started = perf_counter()
    manifest = verify_portable(root, expected_id)
    if (resources.batch_size != 1 or resources.workers != 0 or resources.gradient_accumulation != 1
            or resources.precision not in ("auto", "fp32")):
        raise PortableError("unsupported_portable_runtime")
    try:
        profile = runtime_profile(resources.device)
    except Exception:
        raise PortableError("unsupported_portable_runtime") from None
    if profile not in manifest.runtime_profiles:
        raise PortableError("unsupported_portable_runtime")

    from ..models.anomaly.adapter import isolated_seed
    from ..models.checkpoint import load_verified
    from .visual import _failure

    predictors, bindings, models = {}, {}, {}
    builders = (_build_detector, _build_classifier, _build_anomaly)
    ws = Workspace(root)
    for family, name, build in zip(MODELS, MODEL_NAMES, builders, strict=True):
        component = manifest.components[family]
        try:
            runtime = _runtime(name, resources)
            device = runtime["device"]
            _budget(resources, device, started)
            score = component["score_contract"]
            reference = f"models/{family}/runtime.json"
            raw = read_small(ws.path(reference))
            record = manifest.files[reference]
            if len(raw) != record.bytes or hashlib.sha256(raw).hexdigest() != record.sha256:
                raise PortableError("portable_file_integrity_failure")
            projection = json.loads(raw)
            task = Task(component["task"])
            source_libraries = component["runtime"]["training_libraries"]
            active_libraries = {key: profile.libraries[key] for key in source_libraries}
            permitted_libraries = {
                **source_libraries, "torch": profile.libraries["torch"], "torchvision": profile.libraries["torchvision"],
            }
            if (active_libraries != permitted_libraries
                    or projection["model"] != score["backend_model"]
                    or projection["preprocessing"] != score["preprocessing"]
                    or projection.get("model_settings") != score["backend_settings"]
                    or score["task"] != task or score["class_order"] != list(class_order(task))
                    or (family != "anomaly" and projection["class_order"] != score["class_order"])
                    or component["format"] != REGISTRY[name].checkpoint_format):
                raise ValueError("Incompatible portable model or backend contract.")
            if family == "detection" and (projection["task"] != task or score["capture"] != {
                    "score_floor": manifest.config.fusion.detection_raw_floor, "postprocessing": DETECTOR_CAPTURE[name]}):
                raise ValueError("Incompatible portable detection capture contract.")
            bindings[family] = _binding(family, component, projection)
            checkpoint = {"path": component["reference"].split("/", 2)[2], "epoch": component["epoch"],
                          **component["file"]}
            payload = load_verified(ws.path(f"models/{family}"), checkpoint, component["format"],
                                    component["contract_fingerprint"], artifact_kind=family.title())
            with isolated_seed(0, device):
                predictors[family] = build(name, projection, payload["model"], device, component["sha256"])
            del payload
            _budget(resources, device, started)
            models[family] = {
                "id": str(name), "task": task, "class_order": class_order(task), "run_id": component["run_id"],
                "run_json_sha256": component["run_json_sha256"], "checkpoint": component["checkpoint"],
                "checkpoint_sha256": component["sha256"], "contract_fingerprint": component["contract_fingerprint"],
                "runtime": runtime, "preprocessing": projection["preprocessing"], **bindings[family].record(),
            }
            if family == "anomaly":
                models[family]["score_contract"] = ANOMALY_SCORE_DETAILS[name]
        except PortableError:
            raise
        except Exception as exc:
            raise PortableError(_failure(family, exc, f"portable_{family}_initialization_failed")["code"]) from None
    provenance = {
        "portable_bundle_id": manifest.portable_id, "source_research_bundle_id": manifest.source.bundle_id,
        "source_verification_sha256": manifest.files["source-verification.json"].sha256,
        "resources": resources.model_dump(), "exposure": manifest.exposure, "models": models,
        "input_contract": {"detection": "original_image", "classification": "predicted_roi", "anomaly": "predicted_roi"},
        "fusion": manifest.config.fusion.model_dump(), "profile": manifest.config.profile.model_dump(),
        "code": manifest.engine_code,
    }
    return manifest, VisualInspector(manifest.config, resources, predictors, bindings, provenance)
