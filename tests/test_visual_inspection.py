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

from test_development_protocol import reserved as reserved
from test_prepared_anomaly import _profile
from test_roi_classification import cpu as cpu
from test_roi_classification import run_cli, run_record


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

    thresholded = config.model_copy(update={"fusion": config.fusion.model_copy(update={"roi_raw_floor": 0.25})})
    filtered = VisualInspector(thresholded, inspector.resources, predictors, inspector.bindings, {})
    native.extend([([0, 0, 4, 4], 0, 0.1)] * 100)
    below_floor = filtered.inspect(encoded.getvalue(), "below-floor").record
    assert below_floor["detector"]["native_cap_reached"] is True
    assert below_floor["detector"]["native_cap_affects_roi"] is False
    assert below_floor["execution"] == "complete"
    native[:] = [([0, 0, 4, 4], 0, 0.25)] * 100
    at_floor = filtered.inspect(encoded.getvalue(), "at-floor").record
    assert at_floor["detector"]["native_cap_affects_roi"] is True
    assert any(failure["code"] == "candidate_limit_reached" for failure in at_floor["failures"])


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

    from ict_pipeline.inspection.bundle import export_bundle, verify_bundle
    from ict_pipeline.inspection import bundle as bundle_module

    settings["fusion"]["max_rois"] = 4
    config_path.write_text(json.dumps(settings), encoding="utf-8")
    cli = CliRunner()
    prefix = ["--workspace", str(workspace.root), "--config", str(core)]
    exported = cli.invoke(app, [*prefix, "export", "--visual-config", str(config_path)])
    assert exported.exit_code == 0, (exported.output, exported.exception)
    bundle = json.loads(exported.stdout)
    reference, bundle_id = bundle["bundle"], bundle["bundle_id"]
    bundle_config = VisualConfig.model_validate_json(json.dumps(settings))
    assert export_bundle(workspace, bundle_config, resources)[0] == reference
    manifest, _ = verify_bundle(workspace, reference, bundle_id)
    assert manifest.exposure["shared_protocol_verified"] and not manifest.deployment_eligible
    assert manifest.exposure["calibration_union"]["groups"] > 0
    assert manifest.components["anomaly"]["calibration_status"] == "supplied_roi_diagnostic"
    for command in ("verify", "info"):
        checked = cli.invoke(app, [*prefix, "bundle", command, reference, "--expected-bundle-id", bundle_id])
        assert checked.exit_code == 0 and json.loads(checked.stdout)["bundle_id"] == bundle_id, checked.output
    inspected = cli.invoke(app, [*prefix, "inspect", str(image), "--bundle", reference,
                                "--expected-bundle-id", bundle_id, "--request-id", "from-cli"])
    cli_record = json.loads(inspected.stdout)
    assert cli_record["bundle_id"] == bundle_id and cli_record["objects"]

    corrupt = workspace.root / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    batched = cli.invoke(app, [*prefix, "inspect", str(image), str(corrupt), "--bundle", reference,
                              "--expected-bundle-id", bundle_id])
    assert batched.exit_code == 1, batched.output
    first, second = json.loads(batched.stdout)["items"]
    assert first["source"] == cli_record["source"] and first["state"] == cli_record["state"]
    assert first["bundle_id"] == second["bundle_id"] == bundle_id
    assert first["request_id"] != second["request_id"]
    assert second["state"] == "inference_failed" and not second["objects"]

    for invalid_path in ("../bundle.json", str(workspace.path(reference)), "outputs/bundles/../bundle.json"):
        with pytest.raises(VisualError):
            verify_bundle(workspace, invalid_path)
    with pytest.raises(VisualError, match="bundle_identity_mismatch"):
        verify_bundle(workspace, reference, "0" * 64)
    manifest_path = workspace.path(reference)
    saved_manifest = manifest_path.read_bytes()
    try:
        manifest_path.write_text(json.dumps({**json.loads(saved_manifest), "schema_version": 2}), encoding="utf-8")
        with pytest.raises(VisualError, match="incompatible_bundle"):
            verify_bundle(workspace, reference)
    finally:
        manifest_path.write_bytes(saved_manifest)
    with pytest.raises(VisualError, match="artifact_fingerprint_mismatch"):
        export_bundle(workspace, bundle_config.model_copy(update={"classifier": bundle_config.classifier.model_copy(
            update={"sha256": "0" * 64})}), resources)
    classifier_run = workspace.path(f"{bundle_config.classifier.run}/run.json")
    saved_run = classifier_run.read_bytes()
    try:
        from ict_pipeline.workspace import digest_json

        altered_run = json.loads(saved_run)
        altered_run["contract"]["class_order"].reverse()
        altered_run["contract_fingerprint"] = digest_json(altered_run["contract"])
        classifier_run.write_text(json.dumps(altered_run), encoding="utf-8")
        with pytest.raises(VisualError, match="incompatible_composition"):
            verify_bundle(workspace, reference)
    finally:
        classifier_run.write_bytes(saved_run)
    checkpoint = workspace.path(manifest.components["anomaly"]["reference"])
    with checkpoint.open("r+b") as stream:
        first_byte = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first_byte[0] ^ 1]))
    try:
        with pytest.raises(VisualError, match="artifact_fingerprint_mismatch"):
            verify_bundle(workspace, reference)
    finally:
        with checkpoint.open("r+b") as stream:
            stream.write(first_byte)
    moved = checkpoint.with_suffix(".fixture")
    checkpoint.rename(moved)
    try:
        with pytest.raises(VisualError, match="artifact_missing"):
            verify_bundle(workspace, reference)
    finally:
        moved.rename(checkpoint)
    assert len(list(manifest_path.parent.parent.iterdir())) == 1
    changed_profile = bundle_config.model_copy(update={
        "profile": bundle_config.profile.model_copy(update={"min_width": 1}),
    })
    with monkeypatch.context() as patch:
        patch.setattr(VisualInspector, "from_verified", lambda *args, **kwargs: inspector)

        def failed_write(target, payload):
            assert payload["bundle_id"] != bundle_id
            target.write_bytes(b"partial")
            raise OSError("synthetic interrupted publication")

        patch.setattr(bundle_module, "atomic_write_json", failed_write)
        with pytest.raises(OSError, match="interrupted"):
            export_bundle(workspace, changed_profile, resources)
    assert list(manifest_path.parent.parent.iterdir()) == [manifest_path.parent]

    from importlib.util import find_spec

    if all(find_spec(package) for package in ("fastapi", "httpx", "python_multipart")):
        import socket
        from ipaddress import ip_address

        from fastapi.testclient import TestClient

        from ict_pipeline.api import visual_app

        real_load = visual_app.load_bundle
        loads = []

        def counted_load(*args):
            loads.append(True)
            return real_load(*args)

        offline_connect = socket.socket.connect

        def loopback_connect(sock, address):
            # Windows asyncio builds its self-pipe from a loopback socket pair.
            if isinstance(address, tuple) and ip_address(address[0]).is_loopback:
                return socket.SocketType.connect(sock, address)
            return offline_connect(sock, address)

        monkeypatch.setattr(socket.socket, "connect", loopback_connect)
        monkeypatch.setattr(visual_app, "load_bundle", counted_load)
        api = visual_app.create_visual_app(workspace, reference, resources, expected_id=bundle_id)
        with TestClient(api) as client:
            assert client.get("/health").json() == {"status": "ok"}
            assert client.get("/ready").json()["bundle_id"] == bundle_id
            public = client.get("/v1/models").json()
            assert public["models"]["anomaly"]["id"] == "patchcore"
            assert "reference" not in json.dumps(public)
            payload = image.read_bytes()
            upload = ("../../untouched.png", payload, "application/octet-stream")
            response = client.post("/v1/predictions", files={"image": upload},
                                   data={"details": json.dumps({"request_id": "from-cli", "source_id": "camera"})})
            assert response.status_code == 200, response.text
            assert response.headers["X-Request-ID"] == "from-cli"
            http_record = response.json()
            assert http_record["source_id"] == "camera" and http_record["elapsed_ms"] > 0
            for key in ("schema_version", "request_id", "bundle_id", "source", "state", "execution", "quality",
                        "domain", "coverage", "reasons", "failures", "objects", "rejected_candidates", "detector",
                        "research_only", "deployment_eligible", "research_normal_candidate"):
                assert http_record[key] == cli_record[key], key
            mixed = client.post("/v1/predictions/batch", headers={"X-Request-ID": "lot-1"},
                                files=[("images", upload), ("images", ("empty.png", b"", "image/png"))],
                                data={"details": json.dumps({"items": [{"request_id": "from-cli"}, {}]})})
            assert mixed.status_code == 200, mixed.text
            batch = mixed.json()
            assert batch["request_id"] == "lot-1"
            assert [item["status"] for item in batch["items"]] == [200, 422]
            assert batch["items"][0]["inspection"]["objects"] == http_record["objects"]
            assert len(loads) == 1
        assert api.state.active is None and api.state.executor is None
    assert fingerprint_path(workspace.root / "data") == before
