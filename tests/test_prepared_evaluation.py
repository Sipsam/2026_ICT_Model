"""Deterministic metrics, postprocessing, isolation and artifact integrity checks."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from ict_pipeline.cli import app
from ict_pipeline.evaluation import prepared_metrics as metrics
from ict_pipeline.evaluation.contracts import EvaluationError
from ict_pipeline.evaluation.prepared import Profile, compare, prediction_rows, publish, read_artifact
from ict_pipeline.evaluation.prepared_calibration import apply_calibration, calibrate, load_calibration
from ict_pipeline.evaluation.prepared_policy import Requirements, load_policy, select, select_policy
from ict_pipeline.evaluation.prepared_population import ANOMALY_COHORTS, Role, Task, class_order, group_role, population
from ict_pipeline.workspace import Workspace, digest_json, new_run_id


def classified(logits, label):
    scores = np.exp(logits) / np.exp(logits).sum()
    return {"targets": [{"class_id": label}], "raw_logits": logits, "raw_class_scores": scores.tolist(),
            "predicted_class_id": int(scores.argmax()), "class_order": list(class_order(Task.CLASSIFICATION))}


def test_closed_set_metrics():
    rows = [
        classified([3, 0, 0, 0, 0, 0], 0), classified([2, 0, 0, 0, 0, 0], 1),
        classified([0, 3, 0, 0, 0, 0], 1), classified([0, 0, 3, 0, 0, 0], 0),
    ]
    result = metrics.classification(rows)
    assert result["confusion_matrix"][:2] == [[1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
    assert result["per_class"]["normal"]["precision"] == 0.5
    assert result["per_class"]["cold_solder"]["f1"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == result["weighted_f1"] == pytest.approx(7 / 12)
    assert result["balanced_accuracy"] == result["defect_recall"] == result["normal_specificity"] == 0.5
    assert result["false_positive_rate"] == result["false_negative_rate"] == 0.5
    assert result["binary_ranking"]["auroc"] == 0.625
    assert result["binary_ranking"]["average_precision"] == pytest.approx(7 / 12)
    assert result["per_class"]["short"]["support"] == 0
    assert result["per_class"]["short"]["auroc"] is None
    assert result["macro_average_precision_classes"] == 2


def box(score, category, coords=(0, 0, 10, 10)):
    return {"box": list(coords), "class_id": category, "score": score,
            "class_name": class_order(Task.DEFECT)[category]}


def test_detection_matches_duplicate_and_incomplete_localization():
    row = {
        "source_image_id": "image", "original_size": [50, 50], "coordinate_metadata": {
            "input_size": [64, 64], "resize": "letterbox",
        },
        "targets": [
            {"object_id": "left", "class_id": 0, "box": [0, 0, 10, 10]},
            {"object_id": "right", "class_id": 1, "box": [20, 20, 30, 30]},
        ],
        "detections": [box(0.9, 0), box(0.8, 0), box(0.7, 0, (20, 20, 30, 30))],
    }
    result = metrics.detection([row], Task.DEFECT, Profile())
    assert metrics.box_iou(row["detections"][0]["box"], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert result["tp"] == result["fn"] == result["duplicate_detection_count"] == 1
    assert result["fp"] == 2
    assert result["map50"] == result["map50_95"] == result["average_recall"] == 0.5
    assert result["localization_recall"] == 1 and result["missed_annotated_regions"] == 0
    assert result["background_verified"] is False
    assert result["per_class"][2]["ap50"] is None
    row["detections"].pop()
    assert metrics.detection([row], Task.DEFECT, Profile())["missed_annotated_regions"] == 1


def anomaly_rows():
    return [
        {"cohort": cohort, "raw_anomaly_score": score, "targets": [{"class_id": int(index != 0)}],
         "original_size": [9, 10], "coordinate_metadata": {"original_size": [9, 10], "input_size": [32, 32]},
         "map_size": [32, 32], "anomaly_map": None}
        for index, cohort in enumerate(ANOMALY_COHORTS)
        for score in ((0.0, 1.0), (2.0, 3.0), (0.5, 1.5))[index]
    ]


def test_anomaly_cohorts_operating_point_and_bootstrap():
    rows = anomaly_rows()
    results = metrics.anomaly(rows, 1.0)
    assert results["known_vs_normal"]["auroc"] == 1
    assert results["other_vs_normal"]["auroc"] == 0.75
    assert results["all_eligible_vs_normal"]["auroc"] == 0.875
    assert results["cohorts"][ANOMALY_COHORTS[2]]["median"] == 1
    assert results["confusion_matrix"] == [[1, 1], [1, 3]]
    assert results["known_defect_recall"] == 1 and results["other_defect_recall"] == 0.5
    assert metrics.anomaly(rows[:2], None)["known_vs_normal"]["undefined"]
    for index, row in enumerate(rows):
        row["group_id"] = str(index // 2)
    interval = metrics.group_interval(rows, Task.ANOMALY, Profile(bootstrap_replicates=20))
    assert interval["defined_replicates"] < 20 and interval["interval"]
    assert interval == metrics.group_interval(rows, Task.ANOMALY, Profile(bootstrap_replicates=20))


def mock_evaluation(workspace, task, role, rows, model=None, *, dataset="data-id", id_suffix=""):
    model = model or {"id": task.value, "family": "detection" if task in (Task.REGION, Task.DEFECT) else task.value,
                      "sha256": "a" * 64}
    ident = new_run_id()
    capture = {"score_floor": 0.001} if model["family"] == "detection" else {}
    report = {"schema_version": 1, "kind": "evaluation", "status": "completed", "id": ident,
              "protocol": {"task": task, "role": role, "metric": 1}, "model": model, "dataset_identity": dataset,
              "score_contract": {"model": model, "task": task, "class_order": list(class_order(task)),
                                 "capture": capture, "preprocessing": {}, "prediction_version": 1,
                                 "score": "backend per-box confidence in [0,1] after native candidate filtering"},
              "profile": {"match_iou": 0.5}, "metrics": {"matching": {}}, "timing": {}}
    def group(index):
        for candidate in range(1000):
            name = f"group{role}{index}{id_suffix}:{candidate}"
            if role == Role.RESEARCH or group_role(name) == role:
                return name
        raise AssertionError("Could not assign synthetic development group.")

    entries = [{**row, "sample_id": f"{idx:02}{role}{id_suffix}", "source_image_id": f"image{role}{idx}{id_suffix}",
                "group_id": group(idx), "evaluation_role": role, "research_role": "validation"}
               for idx, row in enumerate(rows)]
    raw = "".join(json.dumps(row) + "\n" for row in entries).encode()
    scope = "outputs/test"
    target = f"{scope}/{ident}/predictions.jsonl"
    report["predictions"] = {"path": target, "count": len(entries), "sha256": sha256(raw).hexdigest()}
    report["population"] = {
        "fingerprint": digest_json([[row["sample_id"], row["source_image_id"], row["group_id"]] for row in entries]),
        "samples": len(entries), "checkpoint_selection_overlap_groups": 0,
        "cohorts": dict(Counter(row["cohort"] for row in rows if "cohort" in row)),
    }
    path = publish(workspace, scope, report)
    workspace.path(target).write_bytes(raw)
    return path.relative_to(workspace.root).as_posix()


def test_temperature_and_policy_roundtrip_cli(tmp_path):
    workspace = Workspace(tmp_path)
    rows = [classified([7, 0, 0, 0, 0, 0], 0), classified([6, 0, 0, 0, 0, 0], 1),
            classified([0, 7, 0, 0, 0, 0], 1), classified([0, 6, 0, 0, 0, 0], 0)]
    fit = mock_evaluation(workspace, Task.CLASSIFICATION, Role.CALIBRATION, rows)
    policy = mock_evaluation(workspace, Task.CLASSIFICATION, Role.POLICY, rows)
    settings = ["--workspace", str(workspace.root), "evaluation"]
    cli = CliRunner().invoke(app, [*settings, "calibrate", fit, "--method", "temperature", "--diagnostic", policy])
    assert cli.exit_code == 0, cli.output
    reference = Path(cli.stdout.strip()).relative_to(workspace.root).as_posix()
    contract = read_artifact(workspace, fit)["score_contract"]
    artifact = load_calibration(workspace, reference, contract)
    diagnostics = artifact["fit_diagnostics"]
    assert diagnostics["scope"] == "in-sample" and artifact["development_diagnostics"]["role"] == "policy"
    assert diagnostics["after"]["negative_log_likelihood"] < diagnostics["before"]["negative_log_likelihood"]
    assert diagnostics["after"]["multiclass_brier"] < diagnostics["before"]["multiclass_brier"]
    assert diagnostics["after"]["binary_defect"]["binary_brier"] > 0
    assert 0 <= diagnostics["after"]["top_label_ece"] <= 1
    assert np.array_equal(apply_calibration(artifact, [row["raw_logits"] for row in rows]).argmax(axis=1), [0, 0, 1, 1])
    for bad in ({**contract, "class_order": list(reversed(contract["class_order"]))},
                {**contract, "model": {**contract["model"], "sha256": "b" * 64}}):
        with pytest.raises(EvaluationError, match="score contract differs"):
            load_calibration(workspace, reference, bad)

    policy_path, status = select_policy(workspace, policy, Requirements(min_defect_recall=0.5),
                                        "outputs/test", reference)
    assert status == "selected"
    saved = load_policy(workspace, policy_path.relative_to(workspace.root).as_posix(), contract,
                        calibration_fingerprint=artifact["artifact_fingerprint"])
    assert saved["search"]["selected"]["metrics"]["defect_recall"] >= 0.5
    for target in (reference, str(policy_path)):
        verified = CliRunner().invoke(app, [*settings, "verify", target, "--against", policy])
        assert verified.exit_code == 0, verified.output
    with pytest.raises(EvaluationError, match="Policy role"):
        select_policy(workspace, fit, Requirements(min_defect_recall=0.5), "outputs/test")
    with pytest.raises(EvaluationError, match="Calibration role"):
        calibrate(workspace, policy, "temperature", "outputs/test")


@pytest.mark.parametrize("method", ["normal-quantile", "logistic"])
def test_anomaly_calibrator_score_meaning_and_reload(tmp_path, method):
    workspace = Workspace(tmp_path)
    reference = mock_evaluation(workspace, Task.ANOMALY, Role.CALIBRATION, anomaly_rows())
    report = read_artifact(workspace, reference)
    path = calibrate(workspace, reference, method, "outputs/test")
    artifact = load_calibration(workspace, path.relative_to(tmp_path).as_posix(), report["score_contract"])
    diagnostic = artifact["fit_diagnostics"]
    assert "calibrated_target_probability" not in diagnostic["before"]
    if method == "logistic":
        assert diagnostic["after"]["calibrated_target_probability"]["binary_brier"] > 0
        assert apply_calibration(artifact, [0])[0] < apply_calibration(artifact, [3])[0]
    else:
        assert "calibrated_target_probability" not in diagnostic["after"]
        assert apply_calibration(artifact, [-1, 0, 0.5, 1]).tolist() == [0, 0.5, 0.5, 1]
    with pytest.raises(EvaluationError, match="finite"):
        apply_calibration(artifact, [float("inf")])
    normal_only = mock_evaluation(workspace, Task.ANOMALY, Role.CALIBRATION, anomaly_rows()[:2])
    with pytest.raises(EvaluationError, match="two distinct"):
        calibrate(workspace, normal_only, "logistic", "outputs/test")


def test_detection_calibration_matches_only_retained_unique_boxes(tmp_path):
    workspace = Workspace(tmp_path)
    row = {"original_size": [50, 50], "coordinate_metadata": {"original_size": [50, 50], "input_size": [64, 64]},
           "class_order": list(class_order(Task.DEFECT)),
           "targets": [{"class_id": 0, "box": [0, 0, 10, 10]}, {"class_id": 1, "box": [20, 20, 30, 30]}],
           "detections": [box(0.9, 0), box(0.8, 0), box(0.7, 0, (20, 20, 30, 30))]}
    reference = mock_evaluation(workspace, Task.DEFECT, Role.CALIBRATION, [row])
    fitted = read_artifact(workspace, calibrate(workspace, reference, "logistic", "outputs/test")
                           .relative_to(tmp_path).as_posix())
    assert fitted["fit_diagnostics"]["target_count"] == 3
    assert fitted["fit_diagnostics"]["positive_targets"] == 1
    assert fitted["target"]["iou"] == 0.5
    policy = mock_evaluation(workspace, Task.DEFECT, Role.POLICY, [row])
    path, status = select_policy(workspace, policy, Requirements(min_localization_recall=1), "outputs/test")
    assert status == "selected"
    result = read_artifact(workspace, path.relative_to(tmp_path).as_posix())["search"]
    assert result["selected"]["threshold"] == 0.7


def test_policy_ties_infeasible_and_undefined():
    totals = Counter(samples=3, defect=1, normal=2)
    scores = {0.8: Counter(fp=1, review=1), 0.5: Counter(tp=1, review=1), 0.2: Counter(fp=1, review=1)}
    selected = select(totals, scores, Requirements(min_defect_recall=1.0, max_normal_fpr=0.5))
    assert selected["selected"]["threshold"] == 0.5
    assert select(totals, scores, Requirements(max_fnr=0.0, max_normal_fpr=0.0))["status"] == "infeasible"
    unsupported = select(totals, scores, Requirements(min_localization_recall=0.8))
    assert unsupported["constraint_failure_counts"]["localization_recall: undefined"] == 4
    assert select(totals, scores, Requirements(target_review_rate=0.0))["selected"]["decision"] == "accept_none"


def test_comparison_and_corrupt_predictions(tmp_path):
    workspace = Workspace(tmp_path)
    rows = anomaly_rows()
    first = mock_evaluation(workspace, Task.ANOMALY, Role.SELECTION, rows)
    other_model = {"family": "anomaly", "id": "alternate", "sha256": "c" * 64}
    second = mock_evaluation(workspace, Task.ANOMALY, Role.SELECTION, rows, other_model)
    assert len(compare(workspace, (first, second))["evaluations"]) == 2
    for incompatible in (
        mock_evaluation(workspace, Task.ANOMALY, Role.SELECTION, rows, dataset="other"),
        mock_evaluation(workspace, Task.ANOMALY, Role.SELECTION, rows, id_suffix="other"),
        mock_evaluation(workspace, Task.ANOMALY, Role.POLICY, rows),
        mock_evaluation(workspace, Task.CLASSIFICATION, Role.SELECTION, []),
    ):
        with pytest.raises(EvaluationError, match="Incompatible"):
            compare(workspace, (first, incompatible))
    report = read_artifact(workspace, first)
    with workspace.path(report["predictions"]["path"]).open("ab") as stream:
        stream.write(b"extra")
    with pytest.raises(EvaluationError, match="SHA-256 mismatch"):
        prediction_rows(workspace, report)
    with pytest.raises((EvaluationError, ValueError)):
        read_artifact(workspace, "outputs/../run.json")


def test_role_partition_removes_selection_groups():
    from types import SimpleNamespace

    members = []
    for i in range(30):
        group = str(i)
        for j in range(2):
            row = SimpleNamespace(object_id=f"{i}:{j}", image_id=f"image{i}", group_id=group,
                                  provider_split="train", object_state="normal")
            from ict_pipeline.evaluation.prepared_population import Member

            members.append(Member(row, Path("unused"), (row,), (0,), (1, 1)))
    exposed = {row.source.group_id for row in members[:10]}
    held = set()
    for role in (Role.SELECTION, Role.CALIBRATION, Role.POLICY):
        rows, info = population(members, Task.CLASSIFICATION, role, exposed)
        groups = {row.source.group_id for row in rows}
        assert info["samples"] == 2 * len(groups)
        assert not (groups & held)
        assert all(group_role(group) == role for group in groups)
        if role != Role.SELECTION:
            assert not (groups & exposed)
        held.update(groups)
