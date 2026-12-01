"""Synthetic checks for the Step 8.1 cache replay, separate from real measurements."""

from scripts.inspection_policy_diagnostics import KNOWN, NORMAL, OTHER, Roi, compare_legacy, search, summarize


def test_replay_distinguishes_binary_typing_review_failure_and_miss():
    image = {
        "group_id": "g", "status": "completed",
        "targets": [
            {"anomaly_cohort": KNOWN, "classification_target": 1, "box": [0, 0, 10, 10]},
            {"anomaly_cohort": OTHER, "classification_target": None, "box": [10, 0, 20, 10]},
            {"anomaly_cohort": KNOWN, "classification_target": 2, "box": [20, 0, 30, 10]},
            {"anomaly_cohort": OTHER, "classification_target": None, "box": [30, 0, 40, 10]},
            {"anomaly_cohort": NORMAL, "classification_target": 0, "box": [40, 0, 50, 10]},
            {"anomaly_cohort": OTHER, "classification_target": None, "box": [50, 0, 60, 10]},
        ],
    }

    def roi(target, predicted, normal, anomaly, failed=False, *, state="matched", box=None):
        event = {"state": state, "target": target, "prediction": {"box": box}}
        return Roi(event, predicted, normal, anomaly, failed, None, None)

    rois = [
        roi(0, 1, 0.01, None, True),  # Classification evidence survives an anomaly failure.
        roi(1, 1, 0.01, 0.1, state="ambiguous"),
        roi(3, 0, 0.99, 0.97),
        roi(4, 0, 0.99, 0.3),
        roi(5, None, None, None, True),
        roi(None, 1, 0.01, 0.1, state="duplicate", box=[40, 0, 50, 10]),
        roi(None, 0, 0.99, 0.2, state="unmatched"),
    ]
    images = [(image, rois)]
    baseline, _ = summarize(images, 0.9, 0.7)
    assert baseline["primary_causes"][KNOWN] == {"automatic_correct_type": 1, "detector_miss": 1}
    assert baseline["primary_causes"][OTHER] == {
        "automatic_type_error": 1, "anomaly_review_conflict": 1, "roi_failure": 1,
    }
    assert baseline["cohorts"][OTHER]["ambiguous"] == 1
    assert baseline["cohorts"][OTHER]["no_positive_evidence"] == 1
    assert baseline["rois"]["research_normal_candidate"] == 2
    assert baseline["images"]["normal"] == 0
    assert baseline["duplicates"]["auto_only_supplier_normal_overlap"] == 1
    assert baseline["duplicates"]["state_or_type_disagreement"] == 1
    assert compare_legacy(baseline, {
        "cohorts": {KNOWN: {"total": 2, "automatic": 1, "blocked": 1, "review": 0},
                    OTHER: {"total": 3, "automatic": 1, "blocked": 2, "review": 1},
                    NORMAL: {"total": 1, "automatic": 0, "blocked": 0, "review": 1}},
        "review_rate": 3 / 7, "automatic_decision_coverage": 3 / 7, "inference_failure_count": 2,
        "automatic_normal_candidate_coverage": 1 / 7, "correct_type_and_localization": 1,
        "image": {"defective": 1},
    }) is None
    p2, _ = summarize(images, 0.9, 0.7, "P2", 0.97)
    assert p2["cohorts"][OTHER]["unknown_type"] == 1
    assert p2["cohorts"][OTHER]["blocked"] == baseline["cohorts"][OTHER]["blocked"]
    assert p2["cohorts"][KNOWN]["correct_type"] == 1
    for family in ("P3", "P4"):
        constrained, _ = summarize(images, 0.9, 0.7, family, 0.97)
        assert constrained["cohorts"][OTHER]["unknown_type"] == 0
    assert rois[2].signals(None, 0.7) == (None, True, True)


def test_search_enforces_tied_scores_and_strictly_higher_anomaly_threshold():
    image = {"targets": [{"anomaly_cohort": OTHER}, {"anomaly_cohort": NORMAL},
                         {"anomaly_cohort": KNOWN}, {"anomaly_cohort": KNOWN}]}
    rois = [Roi({"target": index}, 0, 0.95, score, False, None, None)
            for index, score in enumerate((0.9, 0.9, 0.95, 0.7))]
    assert search([(image, rois)], 0.9, 0.7, "P2", {-1, 0, 1}) == {0: 0.95, 1: 0.9}
    assert search([(image, rois)], 0.9, 0.7, "P4", {0, 1}) == {0: None, 1: None}
