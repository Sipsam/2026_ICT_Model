from ict_pipeline.evaluation.external_region_metrics import summarize
from ict_pipeline.evaluation.external_regions import annotation


def polygon(label, x):
    return {"label": label, "shape_type": "polygon", "points": [[x, 10], [x + 20, 10], [x + 20, 30], [x, 30]]}


def test_annotation_uses_view_semantics_and_spike_extent():
    document = {"imageWidth": 300, "imageHeight": 200, "shapes": [polygon("good", 10)]}
    targets, size = annotation(document, "V1")
    assert targets[0]["target"] == "unknown"
    assert targets[0]["polygon_area_px2"] == 400
    assert size == [300, 200]
    document["shapes"].extend([polygon("spike", 19), polygon("poor_solder", 60)])
    targets, _ = annotation(document, "V2")
    assert [target["target"] for target in targets] == ["unknown", "spike", "other_defect"]


def obj(index, x, score, state, anomaly=False):
    return {
        "roi": {"candidate_index": index, "validated_box": [x, 10, x + 20, 30]},
        "detector": {"raw_score": score, "calibrated_score": score, "localization_signal": True},
        "decision": {"state": state, "defect_type": "short" if state == "defective" else None,
                     "unknown_anomaly": anomaly},
        "classification": None, "anomaly": None, "research_normal_candidate": False,
    }


def test_partial_annotations_keep_detector_misses_and_unknown_background():
    document = {"imageWidth": 300, "imageHeight": 200,
                "shapes": [polygon("exc_solder", 10), polygon("poor_solder", 60), polygon("spike", 100)]}
    targets, _ = annotation(document, "V2")
    sample = {"id": "fixture", "targets": targets, "group": "1", "domain": "V2", "board": "a",
              "component": "resistor", "capture_date": "unknown"}
    record = {"state": "defective", "research_normal_candidate": False, "execution": "complete",
              "objects": [obj(0, 10, 0.9, "review_required", True), obj(1, 10, 0.8, "review_required"),
                          obj(2, 220, 0.7, "defective")]}
    result = summarize([sample], [{"id": "fixture", "record": record, "total_ms": 7,
                                  "ms": {"detection": 3, "classification": 1, "anomaly": 2}}])
    assert result["rates"]["automatic_defect_recall"]["denominator"] == 2
    assert result["rates"]["automatic_defect_recall"]["numerator"] == 0
    assert result["rates"]["evidence_interception"]["numerator"] == 1
    assert result["counts"]["detector_missed_defects"] == 1
    assert result["counts"]["unknown_background_defect_events"] == 1
    assert result["counts"]["spike_polygons"] == 1
    assert result["localization_probability"]["duplicate_negatives"] == 1
    assert result["rates"]["annotated_defect_image_recall"]["numerator"] == 1
    assert result["rates"]["supplier_normal_region_fpr"]["rate"] is None
    assert all(type(value) is int for value in result["by_region_short_side_px"]["<128"]["counts"].values())
