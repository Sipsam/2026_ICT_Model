from copy import deepcopy

import pytest

from scripts.research_normal_diagnostics import KNOWN, NORMAL, OTHER, assess, eligible, rates

LIMITS = (0.80, 0.02, 0.05)


@pytest.fixture
def roi():
    return {
        "target": 0, "match": "matched", "failed": False, "normal": True,
        "localization_signal": True, "anomaly_signal": False,
        "scores": LIMITS, "border": False, "overlap": False,
        "decision": {
            "state": "review_required", "rule": "missing_evidence", "missing_evidence": ["quality_unknown"],
            "unknown_anomaly": False, "supporting_evidence": [], "conflicting_evidence": [],
        },
    }


@pytest.mark.parametrize(("change", "value"), [
    ("failed", True), ("normal", False), ("localization_signal", None), ("anomaly_signal", True),
    ("anomaly_signal", None), ("scores", (None, 0.02, 0.05)), ("scores", (0.80, None, 0.05)),
    ("scores", (0.80, 0.02, None)), ("scores", (0.80, 0.02, float("nan"))),
    ("scores", (0.80, -0.001, 0.05)), ("scores", (0.80, 0.02, 0.05001)),
])
def test_threshold_boundaries_and_invalid_evidence(roi, change, value):
    assert eligible(roi, LIMITS, False)
    roi[change] = value
    assert not eligible(roi, LIMITS, False)


@pytest.mark.parametrize(("change", "value"), [
    ("missing_evidence", ["classification_calibration"]), ("missing_evidence", ["quality_unsupported"]),
    ("supporting_evidence", ["classifier:cold_solder"]),
    ("conflicting_evidence", ["anomaly_above_threshold_classifier_normal"]),
])
def test_p0_evidence_cannot_be_overridden(roi, change, value):
    roi["decision"][change] = value
    assert not eligible(roi, LIMITS, False)


def test_geometry_family_protects_border_and_overlap(roi):
    for key in ("border", "overlap"):
        candidate = {**roi, key: True}
        assert eligible(candidate, LIMITS, False)
        assert not eligible(candidate, LIMITS, True)


def test_image_replay_distinguishes_accepted_defect_from_unlocalized_defect(roi):
    defective = deepcopy(roi)
    defective["target"] = 1
    defective["decision"].update(state="defective", rule="known_defect")
    second_normal = {**roi, "target": 1}
    review = {**second_normal, "scores": (0.80, 0.02, 0.1)}
    images = [
        ("complete", "review_required", [roi, second_normal], [NORMAL, NORMAL], False),
        ("complete", "review_required", [roi], [NORMAL, OTHER], False),
        ("complete", "review_required", [roi], [KNOWN], False),
        ("complete", "defective", [roi, defective], [NORMAL, KNOWN], False),
        ("complete", "review_required", [roi, review], [NORMAL, OTHER], False),
        ("incomplete", "review_required", [roi], [NORMAL], False),
        ("failed", "inference_failed", [], [NORMAL], False),
        ("complete", "review_required", [], [NORMAL], False),
    ]
    p0 = assess(images)
    replay = assess(images, LIMITS)
    report = rates(replay, p0)
    assert replay["image_normal"] == 3
    assert replay["false_normal_images"] == 2
    assert replay["false_normal_images_with_miss"] == 1
    assert replay[f"{KNOWN}_accepted"] == 1 and replay[f"{OTHER}_accepted"] == 0
    assert replay["image_defective"] == p0["image_defective"] == 1
    assert replay["image_failed"] == p0["image_failed"] == 1
    assert replay["image_partial"] == p0["image_partial"] == 1
    assert report["image_false_normal"] == 2 / 4
    assert report["observed_defect_fraction_among_normal_images"] == 2 / 3
    assert report["observed_defect_fraction_among_normal_rois"] == 1 / 7
