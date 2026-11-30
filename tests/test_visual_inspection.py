"""Architecture D geometry, decisions and official sequential CPU inference."""

import json

import pytest
from PIL import Image
from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.config.settings import ResourceSettings
from ict_pipeline.inspection.visual_config import FusionPolicy, InspectionProfile, VisualConfig
from ict_pipeline.models.registry import AnomalyModel, ClassificationModel, DetectionModel
from ict_pipeline.workspace import fingerprint_path

from test_development_protocol import reserved
from test_prepared_anomaly import _profile
from test_roi_classification import cpu, run_cli, run_record


def test_roi_geometry():
    from ict_pipeline.inspection.visual_geometry import extract_roi

    policy = FusionPolicy(detection_raw_floor=0.01, max_rois=2, context_margin_pixels=2)
    box = (-0.25, 5.2, 10.6, 8.5)
    roi = extract_roi(box, (20, 10), "request", "image", "detector", 0, policy)
    assert roi.original_box == box
    assert roi.validated_box == (0, 5.2, 10.6, 8.5)
    assert roi.crop_bounds == (0, 3, 13, 10)
    assert roi.roi_size == (13, 7)
    assert roi == extract_roi(box, (20, 10), "request", "image", "detector", 0, policy)
    for bad, reason in ((box, "out_of_bounds_box"), ((0, 2, float("inf"), 4), "invalid_box"),
                        ((4, 2, 3, 5), "invalid_box"), ((4, 2, 4, 5), "invalid_box"),
                        ((1, 1, 1.5, 10), "roi_too_small")):
        with pytest.raises(ValueError, match=reason):
            extract_roi(bad, (20, 10), "request", "image", "detector", 0,
                        policy.model_copy(update={"box_boundary": "reject"}))


def test_map_padding_overlap_and_coverage():
    import numpy as np
    import torch

    from ict_pipeline.inspection.visual_geometry import coverage, place_map, roi_map
    from ict_pipeline.models.anomaly.prediction import Prediction, ROITransform

    transform = ROITransform((6, 2), (6, 4), (0, 1, 0, 1))
    raw = torch.tensor([[100.0] * 6, [-2.0] * 6, [-2.0] * 6, [100.0] * 6])
    prediction = Prediction("roi", AnomalyModel.PATCHCORE, 4.0, raw, transform)
    mapped = roi_map(prediction).numpy()
    assert mapped.shape == (2, 6)
    assert (mapped == -2).all()
    canvas = np.zeros((6, 10), dtype=np.float32)
    valid = np.zeros((6, 10), dtype=bool)
    place_map(canvas, valid, (1, 1, 7, 3), mapped)
    place_map(canvas, valid, (3, 2, 5, 4), np.full((2, 2), -1, dtype=np.float32))
    assert valid.sum() == 14 and not valid[0, 0]
    assert canvas[1, 1] == -2 and canvas[2, 3] == -1
    profile = InspectionProfile(expected_regions=((1., 1., 5., 5.), (4., 1., 8., 5.)), coverage_iou=0.3,
                                coverage_reference="fixture")
    objects = [
        {"roi": {"roi_id": "a", "validated_box": (2., 1., 7., 5.)},
         "detector": {"localization_signal": True}, "overlapping_rois": []},
        {"roi": {"roi_id": "b", "validated_box": (0., 1., 3., 5.)},
         "detector": {"localization_signal": True}, "overlapping_rois": []},
    ]
    assert coverage(profile, (10, 8), objects)["status"] == "supported"
    objects[1]["overlapping_rois"] = ["a"]
    assert coverage(profile, (10, 8), objects)["matched"] == 1


@pytest.mark.parametrize("detector,classifier,anomaly,failures,missing,expected", [
    ("short", None, False, [], [], "defective"),
    (None, "short", False, ["anomaly"], [], "defective"),
    ("short", "missing", False, [], [], "review_required"),
    ("other_defect", None, False, [], [], "review_required"),
    (None, None, True, [], [], "review_required"),
    (None, None, None, ["anomaly"], [], "inference_failed"),
    (None, None, False, [], ["calibration"], "review_required"),
    (None, None, False, [], [], "normal"),
])
def test_fusion(detector, classifier, anomaly, failures, missing, expected):
    from ict_pipeline.inspection.visual import decide

    decision = decide(detector=detector, classification=classifier, anomaly=anomaly, failures=failures,
                      missing=missing, conflict_policy="review_required", policies={})
    assert decision["state"] == expected
    assert decision["unknown_anomaly"] is (anomaly is True)


def test_aggregation():
    from ict_pipeline.inspection.visual import aggregate

    normal = {"decision": {"state": "normal", "unknown_anomaly": False}, "classification": {}, "anomaly": {}}
    defective = {**normal, "decision": {"state": "defective", "unknown_anomaly": False}}
    assert aggregate([normal], [], "supported", "supported", "supported", detector_completed=True)[0] == "normal"
    assert aggregate([normal], [], "unknown", "supported", "supported", detector_completed=True)[0] == "review_required"
    assert aggregate([normal], [], "supported", "supported", "unknown", detector_completed=True)[0] == "review_required"
    assert aggregate([defective], [{}], "unknown", "unknown", "unknown", detector_completed=True)[0] == "defective"
    assert aggregate([], [], "unknown", "unknown", "unknown", detector_completed=True)[0] == "review_required"
    assert aggregate([], [], "unknown", "unknown", "unknown", detector_completed=False)[0] == "inference_failed"


def test_invalid_input_and_partial_execution():
    from io import BytesIO
    from types import SimpleNamespace

    from ict_pipeline.inspection.visual import VisualInspector
    from ict_pipeline.inspection.visual_artifacts import ScorePolicy
    from ict_pipeline.models.detection.prediction import Transform

    pin = "a" * 64
    config = VisualConfig.model_validate({
        "draft": "data/interim/fixture", "dataset_identity": pin,
        "detector": {"run": "runs/detection", "sha256": pin, "task": "defect_aware"},
        "classifier": {"run": "runs/classifier", "sha256": pin},
        "anomaly": {"run": "runs/anomaly", "sha256": pin},
        "fusion": {"detection_raw_floor": 0.001, "max_rois": 4, "threshold_source": "fixture",
                   "detection_defect_raw_threshold": 0.7},
    })
    image = Image.new("L", (12, 8), 100)
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    native = [([0, 0, 4, 4], 3, 0.8), ([7, 1, float("nan"), 4], 0, 0.5)]

    def capture(pixels, request, **options):
        assert pixels.mode == "RGB"
        return native, Transform(pixels.size, pixels.size, pixels.size, (0, 0), "stretch")

    def broken(*args):
        raise RuntimeError("private/file/path")

    detector = SimpleNamespace(device="cpu", name=DetectionModel.FASTER_RCNN,
                               config=SimpleNamespace(task="defect_aware"), capture=capture)
    model = SimpleNamespace(device="cpu", predict=broken)
    predictors = {"detection": detector, "classification": model, "anomaly": model}
    inspector = VisualInspector(config, ResourceSettings(device="cpu"), predictors,
                                {key: ScorePolicy() for key in predictors}, {})
    record = inspector.inspect(encoded.getvalue(), "partial").record
    assert record["state"] == "defective" and record["execution"] == "incomplete"
    assert [row["code"] for row in record["failures"]] == [
        "invalid_box", "classification_execution_failed", "anomaly_execution_failed",
    ]
    assert "private/file/path" not in json.dumps(record)
    assert record["objects"][0]["decision"]["defect_type"] == "short"
    native.clear()
    empty = inspector.inspect(encoded.getvalue(), "empty").record
    assert empty["state"] == "review_required" and empty["execution"] == "complete"
    assert "no_detections" in empty["reasons"]
    orientation = Image.Exif()
    orientation[274] = 6
    rotated = BytesIO()
    image.save(rotated, format="JPEG", exif=orientation)
    assert inspector.inspect(rotated.getvalue(), "exif").record["failures"][0]["code"] == "invalid_image"
    assert inspector.inspect(encoded.getvalue(), "bad\nrequest").record["failures"][0]["code"] == "invalid_request"


@pytest.mark.cpu_backend
def test_official_visual_cli(reserved, cpu, monkeypatch):
    import logging
    import random

    import numpy as np

    from ict_pipeline.evaluation.prepared import Profile, Request, evaluate, read_artifact, seal
    from ict_pipeline.evaluation.prepared_calibration import calibrate
    from ict_pipeline.evaluation.prepared_policy import Requirements, select_policy
    from ict_pipeline.evaluation.prepared_population import Role, Task, eligible, population
    from ict_pipeline.inspection import visual_artifacts
    from ict_pipeline.inspection.visual import VisualError, VisualInspector
    from ict_pipeline.inspection.visual_artifacts import verify_composition

    pytest.importorskip("anomalib")
    prepared, protocol = reserved
    workspace = prepared.workspace
    before = fingerprint_path(workspace.root / "data")
    specs = [
        ("detector", DetectionModel.FASTER_RCNN, "image_size: 64\nlr: 0.0001\n"),
        ("classifier", ClassificationModel.EFFICIENTNET, "image_size: 64\n"),
        ("anomaly", AnomalyModel.PATCHCORE, _profile(AnomalyModel.PATCHCORE, workspace.root)),
    ]
    settings = {"draft": prepared.draft, "dataset_identity": prepared.identity,
                "development_protocol_identity": protocol.record["identity"], "fusion": {
        "detection_raw_floor": 0.001, "max_rois": 4, "threshold_source": "synthetic-fixture",
        "classification_defect_raw_threshold": 0.8, "anomaly_raw_threshold": 1000.0,
    }}
    for key, model, profile in specs:
        runs = "runs/" + key
        result = run_cli(prepared, model, profile, runs=runs, accumulation=1, batch_size=1,
                         extra=("--protocol-id", protocol.record["identity"]))
        assert result.exit_code == 0, result.output
        run, record = run_record(prepared, runs)
        checkpoint = "last" if key == "anomaly" else "best"
        settings[key] = {
            "run": run.relative_to(workspace.root).as_posix(), "sha256": record["checkpoints"][checkpoint]["sha256"],
        }
        if key == "detector":
            settings[key]["task"] = "inspection_region"

    config = VisualConfig.model_validate_json(json.dumps(settings))
    resources = ResourceSettings(device="cpu")
    verify_composition(workspace, config)
    cpu_rng = cpu.get_rng_state().clone()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    image_open, torch_load = Image.open, cpu.load
    logger = logging.getLogger()
    logging_state = (logger.level, tuple(logger.handlers))
    inspector = VisualInspector.load(workspace, config, resources)
    assert cpu.equal(cpu_rng, cpu.get_rng_state())
    assert random.getstate() == python_rng
    assert np.array_equal(numpy_rng[1], np.random.get_state()[1])
    assert (Image.open, cpu.load) == (image_open, torch_load)
    assert (logger.level, tuple(logger.handlers)) == logging_state
    image = next(prepared.detection_view("validation", "inspection_region")).image
    prediction = inspector.inspect(image, "official", heatmaps=True)
    assert prediction.record["objects"]
    assert all(item["classification"] and item["anomaly"] for item in prediction.record["objects"])
    for item in prediction.record["objects"]:
        roi = item["roi"]
        assert item["classification"]["roi_id"] == item["anomaly"]["roi_id"] == roi["roi_id"]
        assert prediction.maps[roi["roi_id"]][1].shape == roi["roi_size"][::-1]
    assert not prediction.record["deployment_eligible"]
    assert prediction.record["coverage"]["status"] == "unknown"
    assert inspector.inspect(image.read_bytes(), "official").record == prediction.record
    assert inspector.inspect(b"broken png", "broken").record["failures"] == [{"stage": "input", "code": "invalid_image"}]
    assert inspector.inspect(image, "official").record == prediction.record
    with pytest.raises(VisualError, match="artifact_fingerprint_mismatch"):
        VisualInspector.load(workspace, config.model_copy(update={"classifier": config.classifier.model_copy(
            update={"sha256": "0" * 64})}), ResourceSettings(device="cpu"))
    for key, reference in (
        ("detector", config.detector.model_copy(update={"task": "defect_aware"})),
        ("classifier", config.classifier.model_copy(update={"run": config.detector.run, "sha256": config.detector.sha256})),
    ):
        with pytest.raises(VisualError, match="incompatible_composition"):
            VisualInspector.load(workspace, config.model_copy(update={key: reference}), resources)

    derived = "outputs/derived"
    for key, method in (("detector", "raw"), ("classifier", "temperature"), ("anomaly", "normal-quantile")):
        reference = settings[key]
        reports = {}
        for role in (Role.CALIBRATION, Role.POLICY):
            path = evaluate(Request(workspace, reference["run"], prepared.draft, prepared.identity,
                                    reference["sha256"], role, Profile(), resources, "outputs/evaluation"))
            reports[role] = path.relative_to(workspace.root).as_posix()
        calibration = calibrate(workspace, reports[Role.CALIBRATION], method, derived)
        calibration_ref = calibration.relative_to(workspace.root).as_posix()
        path, status = select_policy(workspace, reports[Role.POLICY], Requirements(target_review_rate=1.0),
                                     derived, calibration_ref)
        assert status == "selected"
        for kind, artifact in (("calibration", calibration), ("policy", path)):
            relative = artifact.relative_to(workspace.root).as_posix()
            reference[kind] = {"reference": relative, "sha256": read_artifact(workspace, relative)["artifact_fingerprint"]}

    del settings["fusion"]["classification_defect_raw_threshold"], settings["fusion"]["anomaly_raw_threshold"]
    with pytest.raises(VisualError, match="calibration_or_policy_incompatible"):
        VisualInspector.load(workspace, VisualConfig.model_validate_json(json.dumps(settings)), resources)
    settings["allow_supplied_roi_diagnostics"] = True
    bound = VisualConfig.model_validate_json(json.dumps(settings))
    rows, _ = eligible(prepared, Task.REGION)
    members, _ = population(rows, Task.REGION, Role.CALIBRATION, set())
    foreign_group = members[0].source.group_id
    original_selection = visual_artifacts.selection_groups

    def leaking_selection(rows, task, contract):
        groups = original_selection(rows, task, contract)
        return groups | {foreign_group} if task == Task.CLASSIFICATION else groups

    with monkeypatch.context() as patch:
        patch.setattr(visual_artifacts, "selection_groups", leaking_selection)
        with pytest.raises(VisualError, match="calibration_or_policy_incompatible"):
            VisualInspector.load(workspace, bound, resources)
    wrong = bound.classifier.model_copy(update={"calibration": bound.anomaly.calibration})
    with pytest.raises(VisualError, match="calibration_or_policy_incompatible"):
        VisualInspector.load(workspace, bound.model_copy(update={"classifier": wrong}), resources)
    reference = "outputs/derived/infeasible.json"
    infeasible = read_artifact(workspace, bound.detector.policy.reference)
    del infeasible["artifact_fingerprint"]
    infeasible["search"].update(status="infeasible", selected=None)
    infeasible = seal(infeasible)
    workspace.path(reference, writable=True).write_text(json.dumps(infeasible), encoding="utf-8")
    rejected = bound.detector.policy.model_copy(update={"reference": reference, "sha256": infeasible["artifact_fingerprint"]})
    with pytest.raises(VisualError, match="calibration_or_policy_incompatible"):
        VisualInspector.load(workspace, bound.model_copy(update={
            "detector": bound.detector.model_copy(update={"policy": rejected}),
        }), resources)

    # Capture every native candidate in the configuration used for the real CLI publication.
    settings["fusion"]["max_rois"] = 100
    config_path = workspace.root / "visual.yaml"
    config_path.write_text(json.dumps(settings), encoding="utf-8")
    core = workspace.root / "core.yaml"
    result = CliRunner().invoke(app, ["--workspace", str(workspace.root), "--config", str(core), "inspect",
                                    str(image), "--request-id", "from-cli", "--visual-config", str(config_path),
                                    "--visual-output", "outputs/visual", "--visualize"])
    assert result.exit_code in (0, 1), result.output
    record = json.loads(result.stdout)
    assert record["objects"] and record["request_id"] == "from-cli"
    assert record["provenance"]["exposure"]["shared_protocol_verified"]
    assert record["provenance"]["exposure"]["calibration_union"]["groups"] > 0
    assert all(item["classification"]["calibrated_class_scores"] for item in record["objects"])
    assert all(item["anomaly"]["normal_quantile"] is not None and item["anomaly"]["calibrated_score"] is None
               and item["anomaly"]["anomaly_signal"] is None for item in record["objects"])
    (saved,) = (workspace.root / "outputs/visual").iterdir()
    assert json.loads((saved / "inspection.json").read_bytes()) == record
    with np.load(saved / "image-heatmap.npz", allow_pickle=False) as heatmap:
        assert heatmap["valid_mask"].any()
        assert heatmap["raw_map"].shape == (record["source"]["height"], record["source"]["width"])
    assert fingerprint_path(workspace.root / "data") == before
