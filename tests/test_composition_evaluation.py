"""Synthetic checks for inspection denominators and detector-dependent artifacts."""

from types import SimpleNamespace

import pytest

from ict_pipeline.evaluation.composition import FUSION, _cache, _validate, match_image
from ict_pipeline.evaluation.composition_metrics import matched_records, raw_signals, score_roc
from ict_pipeline.evaluation.contracts import EvaluationError
from ict_pipeline.evaluation.prepared_population import ANOMALY_COHORTS, Task
from ict_pipeline.inspection.visual_geometry import extract_roi
from ict_pipeline.workspace import Workspace


def target(object_id, box, cohort, label):
    return {"object_id": object_id, "box": box, "class_id": 0,
            "classification_target": label, "anomaly_cohort": cohort,
            "condition": "normal" if cohort == ANOMALY_COHORTS[0] else "defect"}


def detection(box, score):
    return {"box": box, "score": score, "class_id": 0}


def test_matching_keeps_missing_duplicate_unmatched_and_ambiguous():
    normal, known, other = ANOMALY_COHORTS
    image = {
        "status": "completed", "source_image_id": "image-a",
        "targets": [
            target("a", [0, 0, 20, 20], known, 4),
            target("b", [2, 0, 22, 20], other, None),
            target("c", [60, 60, 80, 80], normal, 0),
            target("d", [70, 0, 80, 20], known, 1),
        ],
        "detections": [
            detection([0, 0, 20, 20], 0.90), detection([2, 0, 22, 20], 0.85),
            detection([0, 0, 20, 20], 0.80), detection([50, 0, 55, 5], 0.75),
            detection([60, 60, 80, 80], 0.70), detection([70, 0, 80, 20], 0.20),
        ],
    }
    events = match_image(image)
    assert [event["state"] for event in events] == ["ambiguous", "ambiguous", "duplicate", "unmatched", "matched"]
    assert [event["target"] for event in events] == [0, 1, None, None, 2]
    for i, event in enumerate(events):
        event["roi_id"] = f"roi-{i}"
    cls = [{"sample_id": f"roi-{i}", "status": "completed", "predicted_class_id": label,
            "raw_logits": [0.0] * 6} for i, label in enumerate((4, 0, 0, 1, 0))]
    ano = [{"sample_id": f"roi-{i}", "status": "completed", "raw_anomaly_score": value}
           for i, value in enumerate((0.1, 0.9, 0.1, 0.1, 0.1))]
    data = {"rows": {"detector": [image], "classifier": cls, "anomaly": ano}, "matches": {"image-a": events}}
    paired = matched_records(data, "detector", "classifier", Task.CLASSIFICATION)
    assert [row["targets"][0]["object_id"] for row in paired] == ["c"]
    report = score_roc(data, "detector", "classifier", "anomaly", raw_signals(0.5))
    assert report["automatic_defect_recall"] == pytest.approx(1 / 3)
    assert report["blocked_defect_recall"] == pytest.approx(2 / 3)
    assert report["other_defect_recall"] == 0
    assert report["other_defect_blocked_recall"] == 1
    assert report["errors"]["detector_miss"] == 1
    assert report["errors"]["classifier_normal_recovered_by_anomaly"] == 1
    assert report["unknown_background_defect_decisions"] == 1
    assert report["image"]["specificity"] is None


def test_cache_requires_identity_coverage_and_reports_hits(tmp_path):
    study = SimpleNamespace(workspace=Workspace(tmp_path), directory="outputs/study")
    bases = [{"sample_id": "crop", "original_size": [20, 20]}]
    failed = {**bases[0], "status": "failed", "failure": {"stage": "predict"}, "seconds": 0.0}
    key = {"detector": "first", "role": "selection"}
    validate = lambda row, base: _validate(row, base, Task.CLASSIFICATION)
    _, created = _cache(study, key, bases, validate, lambda: ([failed], {}))
    _, loaded = _cache(study, key, bases, validate)
    assert created["hit"] is False and loaded["hit"] is True
    assert created["fingerprint"] == loaded["fingerprint"]
    with pytest.raises(EvaluationError, match="have not been collected"):
        _cache(study, {**key, "detector": "second"}, bases, validate)
    with pytest.raises(EvaluationError, match="incomplete coverage"):
        _cache(study, key, [], validate)


def test_roi_identity_includes_detector_margin_and_contract():
    box = (0, 0, 20, 20)
    size = (20, 20)
    base = extract_roi(box, size, "image", "image-sha", "det-a", 0, FUSION)
    different_detector = extract_roi(box, size, "image", "image-sha", "det-b", 0, FUSION)
    margin = FUSION.model_copy(update={"context_margin_pixels": 4})
    different_margin = extract_roi(box, size, "image", "image-sha", "det-a", 0, margin)
    assert base.crop_bounds == different_margin.crop_bounds
    assert len({base.roi_id, different_detector.roi_id, different_margin.roi_id}) == 3


@pytest.mark.parametrize("field", ["detector_run_sha256", "roi", "score"])
def test_roi_binding_rejects_mismatch_before_reserved_population_access(monkeypatch, field):
    from ict_pipeline.evaluation import roi_binding

    contract = {"detector_run_sha256": "detector", "roi": {"context_margin_pixels": 0}}
    expected = {"preprocessing": "rgb"}
    artifact = {"role": "calibration", "input_contract": roi_binding.INPUT,
                "predicted_roi": dict(contract), "score_contract": dict(expected), "research_only": True}
    if field == "score":
        artifact["score_contract"]["preprocessing"] = "gray"
    else:
        artifact["predicted_roi"][field] = "changed"
    monkeypatch.setattr(roi_binding, "score_context", lambda *_: contract)
    with pytest.raises(EvaluationError, match="different detector, geometry or score contract"):
        roi_binding._population(None, None, artifact, None, None, None, expected, set())
