"""Exercise reserved groups through actual prepared training and evaluation."""

import json
from pathlib import Path
from random import Random

import pytest
from PIL import Image
from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.data.image_contracts import DatasetPolicy
from ict_pipeline.data.object_dataset import prepare_objects
from ict_pipeline.data.prepared_dataset import PreparedDataset
from ict_pipeline.evaluation.development_protocol import DevelopmentProtocol, exposure_record
from ict_pipeline.evaluation.contracts import EvaluationError
from ict_pipeline.evaluation.prepared_calibration import calibration_population
from ict_pipeline.evaluation.prepared import prediction_rows, read_artifact
from ict_pipeline.evaluation.prepared_population import Role, Task, development_support, eligible, group_role, population, selection_groups
from ict_pipeline.models.contracts import TrainingError
from ict_pipeline.models.registry import AnomalyModel, ClassificationModel, DetectionModel
from ict_pipeline.workspace import Workspace, fingerprint_path

from test_image_dataset import policy, sample
from test_prepared_anomaly import _profile
from test_roi_classification import cpu, run_cli, run_record


@pytest.fixture
def reserved(tmp_path):
    random = Random(351)
    for index in range(18):
        _, path, label = sample(tmp_path, f"protocol-{index}", "white", (7, 23, 17), box=(2, 3, 8, 6),
                            split="train" if index % 2 else "validation")
        # Make the eligible normal and defect crops distinct and non-overlapping.
        document = json.loads(label.read_bytes())
        for offset, annotation in enumerate(document["annotations"]):
            annotation["bbox"][0] += offset * 9
        label.write_text(json.dumps(document), encoding="utf-8")
        Image.frombytes("RGB", (32, 24), random.randbytes(32 * 24 * 3)).save(path)
    workspace = Workspace(tmp_path)
    # run_cli uses the existing shared ROI-draft path.
    draft = "data/interim/roi-draft"
    prepare_objects(workspace, DatasetPolicy.model_validate_json(json.dumps(policy())), draft, 0.67)
    dataset = PreparedDataset(workspace, draft)
    return dataset, DevelopmentProtocol.build(dataset)


def test_shared_group_assignment(reserved):
    dataset, protocol = reserved
    assert DevelopmentProtocol.build(dataset).record == protocol.record
    assert sum(row["source_images"] for row in protocol.record["roles"].values()) == 18
    observed = {row.group_id: "train" for row in dataset._rows.values() if row.draft_split == "train"}
    for task in Task:
        rows, _ = eligible(dataset, task)
        for role in (Role.SELECTION, Role.CALIBRATION, Role.POLICY):
            members, counts = population(rows, task, role, set())
            assert counts["groups"] > 0
            for member in members:
                assert observed.setdefault(member.source.group_id, role) == role
                assert group_role(member.source.group_id) == role
    with pytest.raises(TrainingError, match="identity"):
        DevelopmentProtocol.verify(dataset, "0" * 64)
    with pytest.raises(TrainingError, match="eligible Train and Selection"):
        protocol.exposure([], [], "fixture")
    classification, _ = eligible(dataset, Task.CLASSIFICATION)
    with pytest.raises(EvaluationError, match="support below requested minimum"):
        development_support(dataset, Task.CLASSIFICATION, classification, 1)
    anomaly, _ = eligible(dataset, Task.ANOMALY)
    assert all(row["candidates"]["verified_normal"] == 0
               for row in development_support(dataset, Task.ANOMALY, anomaly, 1).values())
    args = ["--workspace", str(dataset.workspace.root), "evaluation", "population", "--dataset", dataset.draft,
            "--expected-id", dataset.identity]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["development_protocol"] == protocol.record
    assert set(report["tasks"]) == set(Task)
    unsupported = CliRunner().invoke(app, [*args, "--task", "classification", "--min-support", "1"])
    assert unsupported.exit_code == 1 and "support below requested minimum" in unsupported.output


@pytest.mark.parametrize("name", [ClassificationModel.EFFICIENTNET, *DetectionModel,
                                 AnomalyModel.PATCHCORE, AnomalyModel.EFFICIENTAD])
def test_actual_reserved_training(reserved, cpu, monkeypatch, name):
    dataset, protocol = reserved
    identity = protocol.record["identity"]
    root = dataset.workspace.root
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    model_args = ("--protocol-id", identity)
    observed = {"train": [], "selection": []}

    def capture(rows, source_of):
        sources = [source for row in rows for source in source_of(row)]
        role = "train" if sources[0].draft_split == "train" else "selection"
        if role == "selection":
            assert all(protocol.selects(source) for source in sources)
        observed[role].append(exposure_record(sources))

    if isinstance(name, ClassificationModel):
        from ict_pipeline.models.roi import training

        original = training.CropDataset

        def crop(samples, *args):
            capture(samples, lambda row: [row.source])
            return original(samples, *args)

        monkeypatch.setattr(training, "CropDataset", crop)
        task, profile = Task.CLASSIFICATION, "image_size: 64\nepochs: 2\ntrain_limit: 3\n"
        model_args += ("--stop-after-epoch", "1")
    elif isinstance(name, DetectionModel):
        from ict_pipeline.models.detection import faster_rcnn, training, yolo26

        def images(rows):
            capture(rows, lambda row: [target.source for target in row.targets])

        if name == DetectionModel.RF_DETR:
            pytest.importorskip("rfdetr.training")
            original = training.export_coco

            def export(workspace, cohort, *args, **kwargs):
                assert kwargs["protocol_identity"] == identity
                path = original(workspace, cohort, *args, **kwargs)
                for folder, rows in (("train", cohort.train), ("valid", cohort.validation)):
                    images(rows)
                    doc = json.loads((path / folder / "_annotations.coco.json").read_bytes())
                    assert [item["source_image_id"] for item in doc["images"]] == [row.image_id for row in rows]
                return path

            monkeypatch.setattr(training, "export_coco", export)
        elif name == DetectionModel.YOLO:
            pytest.importorskip("ultralytics")
            original = yolo26.PreparedYOLODataset.__init__

            def init(self, rows, *args):
                images(rows)
                original(self, rows, *args)

            monkeypatch.setattr(yolo26.PreparedYOLODataset, "__init__", init)
        else:
            original = faster_rcnn.Images

            def loader(rows):
                images(rows)
                return original(rows)

            monkeypatch.setattr(faster_rcnn, "Images", loader)
        task, profile = Task.DEFECT, "task: defect_aware\nimage_size: 64\ntrain_limit: 1\nvalidation_limit: 1\n"
        if name == DetectionModel.FASTER_RCNN:
            profile += "lr: 0.0001\n"
    else:
        pytest.importorskip("anomalib")
        from ict_pipeline.models.anomaly import training

        original = training.CropDataset

        def roi(rows, *args):
            capture(rows, lambda row: [row.source])
            if rows[0].source.draft_split == "train":
                assert all(row.source.object_state == "normal" for row in rows)
            return original(rows, *args)

        monkeypatch.setattr(training, "CropDataset", roi)
        task = Task.ANOMALY
        profile = _profile(name, root).replace("epochs: 2", "epochs: 1") + "train_limit: 2\nvalidation_limit: 1\n"
    before = [fingerprint_path(root / "data" / folder) for folder in ("raw", "interim")]
    result = run_cli(dataset, name, profile, extra=model_args, runs="runs/protocol", batch_size=1, accumulation=1)
    assert result.exit_code == 0, result.output
    run, metadata = run_record(dataset, "runs/protocol")
    if isinstance(name, ClassificationModel):
        assert metadata["status"] == "interrupted"
        assert metadata["checkpoints"]["best"]["epoch"] == 1
        wrong = run_cli(dataset, name, profile, stage="resume", runs="runs/mismatch",
                        extra=("--resume-from", str(run), "--protocol-id", "0" * 64), batch_size=1, accumulation=1)
        assert wrong.exit_code == 1 and "Development Protocol identity" in wrong.output
        changed = run_cli(dataset, name, profile.replace("train_limit: 3", "train_limit: 2"),
                          stage="resume", runs="runs/changed", extra=("--resume-from", str(run), "--protocol-id", identity),
                          batch_size=1, accumulation=1)
        assert changed.exit_code == 1 and "original Train and Selection populations" in changed.output
        resumed = run_cli(dataset, name, profile, stage="resume", runs="runs/resumed",
                          extra=("--resume-from", str(run), "--protocol-id", identity), batch_size=1, accumulation=1)
        assert resumed.exit_code == 0, resumed.output
        run, metadata = run_record(dataset, "runs/resumed")
    assert metadata["status"] == "completed"
    exposure = metadata["contract"]["development"]
    assert exposure["protocol"] == protocol.record
    for role in ("train", "selection"):
        assert observed[role] and all(item == exposure[role] for item in observed[role])
    if name == AnomalyModel.EFFICIENTAD:
        assert metadata["auxiliary_exposure"]["eligible_images"] == 1
        assert metadata["history"][0]["effective"]["auxiliary_exposure"]["unique_images"] == 1
    if name == DetectionModel.RF_DETR:
        assert metadata["history"][0]["backend_train_exposure"] == exposure["train"]
    if isinstance(name, DetectionModel):
        assert metadata["checkpoints"]["best"]["epoch"] == 1
    assert [fingerprint_path(root / "data" / folder) for folder in ("raw", "interim")] == before
    if name not in (ClassificationModel.EFFICIENTNET, DetectionModel.FASTER_RCNN, AnomalyModel.PATCHCORE):
        return

    cli = CliRunner()
    settings = ["--workspace", str(root), "--config", str(root / "core.yaml")]
    pin = metadata["checkpoints"].get("best", metadata["checkpoints"]["last"])["sha256"]
    reports = {}
    for role in (Role.SELECTION, Role.CALIBRATION, Role.POLICY):
        result = cli.invoke(app, [*settings, "evaluate", "--run", str(run), "--dataset", dataset.draft,
                                  "--expected-id", dataset.identity, "--artifact-sha256", pin, "--role", role.value])
        assert result.exit_code == 0, result.output
        reports[role] = result.stdout.strip()
        report = json.loads(Path(reports[role]).read_bytes())
        assert report["protocol"]["development_protocol_identity"] == identity
        if role != Role.SELECTION:
            assert report["population"]["checkpoint_selection_overlap_groups"] == 0

    method = {Task.CLASSIFICATION: "temperature", Task.DEFECT: "raw", Task.ANOMALY: "normal-quantile"}[task]
    calibrated = cli.invoke(app, [*settings, "evaluation", "calibrate", reports[Role.CALIBRATION], "--method", method])
    assert calibrated.exit_code == 0, calibrated.output
    config = root / "policy.yaml"
    config.write_text("target_review_rate: 0.5\n", encoding="utf-8")
    selected = cli.invoke(app, [*settings, "evaluation", "policy", reports[Role.POLICY],
                                "--calibration", calibrated.stdout.strip(), "--requirements", str(config)])
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.stdout)["status"] == "selected"
    if task == Task.CLASSIFICATION:
        def artifact(path):
            return read_artifact(dataset.workspace, Path(path).relative_to(root).as_posix())

        fit = artifact(reports[Role.CALIBRATION])
        policy = artifact(reports[Role.POLICY])
        calibration = artifact(calibrated.stdout.strip())
        with pytest.raises(EvaluationError, match="overlap by group or source image"):
            calibration_population(dataset.workspace, calibration, policy, prediction_rows(dataset.workspace, fit))
        policy["protocol"]["development_protocol_identity"] = "0" * 64
        with pytest.raises(EvaluationError, match="Protocol identities differ"):
            calibration_population(dataset.workspace, calibration, policy, [])
        contract = metadata["contract"]
        contract["development"]["selection"]["objects"] += 1
        with pytest.raises(EvaluationError, match="verify the Development Protocol Selection exposure"):
            selection_groups(eligible(dataset, task)[0], task, contract)
