from io import BytesIO
from zipfile import ZipFile

import pytest
from PIL import Image, PngImagePlugin

from ict_pipeline.data.model import DataError
from ict_pipeline.evaluation.contracts import EvaluationError
from ict_pipeline.evaluation.external_crop_metrics import summarize
from ict_pipeline.evaluation.external_crops import Crop, _archive_members, _population
from ict_pipeline.evaluation.prepared import sha256


def png(color, comment):
    output = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", comment)
    Image.new("RGB", (16, 16), color).save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


def test_audit_retains_byte_and_decoded_duplicate_evidence():
    output = BytesIO()
    dev = png("red", "development")
    data = [dev, png("red", "different encoding"), png("blue", "a"), png("blue", "b"),
            png("white", "label a"), png("white", "label b"), png("gray", "distinct")]
    labels = ["normal", "normal", "normal", "normal", "short", "normal", "other_defect"]
    crops = [Crop(f"x/{index}.png", "fixture", label, label) for index, label in enumerate(labels)]
    with ZipFile(output, "w") as archive:
        for crop, raw in zip(crops, data, strict=True):
            archive.writestr(crop.member, raw)
    with ZipFile(output) as archive:
        assert len(_archive_members(archive)[0]) == len(crops)
        rows, audit = _population(archive, crops, {sha256(dev)}, lambda *_: None)
    assert audit["matched_source_file_bytes"] == 1
    assert audit["within_source_decoded_pairs"] == 3
    assert audit["eligible"] == 2
    assert audit["exclusions"] == {
        "development_file_overlap": 2, "redundant_decoded_duplicate": 1, "conflicting_decoded_duplicate": 2,
    }
    assert rows[-1]["target"] == "other_defect"


@pytest.mark.parametrize("names", [("../x.png",), ("a/X.png", "a/x.png"), ("/x.png",)])
def test_archive_rejects_unsafe_member_names(names):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name in names:
            archive.writestr(name, b"test")
    with ZipFile(output) as archive, pytest.raises((DataError, EvaluationError)):
        _archive_members(archive)


def test_metrics_keep_failures_and_other_defects_in_denominators():
    labels = ["normal", "short", "other_defect", "short"]
    population = [{"id": str(i), "target": target, "domain": "fixture", "size": [15, 42], "group": str(i),
                   "source_label": target} for i, target in enumerate(labels)]
    classifier = [
        {"predicted_class": "normal", "defect_signal": False, "class_scores": [1, 0, 0, 0, 0, 0], "failures": []},
        {"predicted_class": "short", "defect_signal": True, "class_scores": [0, 0, 0, 1, 0, 0], "failures": []},
        {"predicted_class": "normal", "defect_signal": False, "class_scores": [1, 0, 0, 0, 0, 0], "failures": []},
        {"failures": [{"code": "failure"}]},
    ]
    anomaly = [{"raw_score": i, "anomaly_signal": i > 0, "failures": []} if i < 3 else
               {"failures": [{"code": "failure"}]} for i in range(4)]
    predictions = [{"id": str(i), "classification": classifier[i], "anomaly": anomaly[i],
                    "ms": {"classification": 5, "anomaly": 20}, "total_ms": 26} for i in range(4)]
    result = summarize(population, predictions)
    assert result["rates"]["classifier_threshold_recall"] == {"numerator": 1, "denominator": 3, "rate": 1 / 3}
    assert result["rates"]["other_defect_anomaly_only_evidence"]["numerator"] == 1
    assert result["rates"]["correct_type_at_classifier_threshold"]["denominator"] == 2
    assert result["scores"]["ranking"]["all"]["positives"] == 2
    assert result["scores"]["probability_diagnostics"]["class_raw"]["categorical_available"] == 2
    assert result["type"]["truth_classes"] == ["normal", "short"]
    assert result["failures"] == {"classification": 1, "anomaly": 1}
    assert result["intervals"]["classifier_threshold_recall"]["defined_replicates"] > 0
    with pytest.raises(EvaluationError):
        summarize(population, predictions[::-1])
