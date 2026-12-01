import json
from pathlib import Path

import pytest

from ict_pipeline.data.preprocessing.common import write_json
from ict_pipeline.data.preprocessing.leakage import file_sha
from ict_pipeline.evaluation.product import classification_metrics, read_artifact, write_artifact
from ict_pipeline.evaluation.product_protocol import ExperimentReport, FrozenValidation
from ict_pipeline.inspection.contracts import ProductModelIdentity
from ict_pipeline.multimodal import analysis
from ict_pipeline.models.weights import LAYOUTS
from ict_pipeline.multimodal.audit import Cohort
from ict_pipeline.multimodal.model_config import FusionConfig, ImageEncoderConfig
from ict_pipeline.multimodal.preprocessing import PreprocessingState
from ict_pipeline.multimodal.training_plan import (
    DetectorInitialization, ProductTrainingConfig, ProductTrainingPlan, _load_index, _views,
)
from ict_pipeline.pipeline.store import digest_json

from product_training_fixtures import product_training_profile as product_training_profile


def _run(profile: ProductTrainingConfig, folder: Path, role: analysis.ModelRole, epoch: int) -> Path:
    frozen = read_artifact(profile.validation.cohort, FrozenValidation)
    cohort, seal, _ = _load_index(profile, frozen, lambda *_: None)
    state = PreprocessingState.load(profile.preprocessing)
    architecture = profile.architecture.model_copy(update={
        "image": ImageEncoderConfig.model_validate({"kind": "faster_rcnn_fpn", "detector": {"image_size": 640}}),
        "fusion": FusionConfig(kind="concat" if role == "concat" else "late"),
        "target_policy": "smt-view-class-presence-v1",
    })
    config = profile.model_copy(update={
        "architecture": architecture, "branch": "paired" if role == "concat" else "image",
        "checkpoint_policy": "best_validation", "selection_metric": "macro_auroc",
        "validation": profile.validation.model_copy(update={"frequency": "each_epoch"}),
        "detector_initialization": profile.detector_initialization or
        DetectorInitialization(path=folder / "unused.pt", sha256="a" * 64),
    })
    train, validation, counts = _views(config, cohort, state, frozen)
    plan = ProductTrainingPlan(config, folder, state, train, validation, frozen, {}, "", 0, 0, 0)
    protocol = plan.validation_protocol()
    epoch_dir = folder / f"epoch-{epoch:06d}"
    epoch_dir.mkdir(parents=True)
    model = epoch_dir / "model.pt"
    model.write_bytes(b"mock selected checkpoint")
    (folder / "sensor-state.json").write_bytes(profile.preprocessing.read_bytes())
    scores = {sid: (0.7, 0.1, 0.1, 0.1, 0.1) for sid in frozen.identity.sample_ids}
    identity = ProductModelIdentity(
        checkpoint_format="ict-multimodal-state-v1", checkpoint_sha256=file_sha(model),
        architecture_version=1, architecture_fingerprint="b" * 64,
        image_encoder="faster_rcnn_fpn", image_encoder_version=1, sensor_encoder="mlp", sensor_encoder_version=1,
        preprocessing_version=1, preprocessing_fingerprint=state.fingerprint,
        image_preprocessing_fingerprint=protocol.image_preprocessing_fingerprint,
        window_policy=state.config.window_policy, fusion=architecture.fusion.kind, fusion_version=1,
        fusion_fingerprint=digest_json(architecture.fusion.model_dump(mode="json")),
        device="cpu", seed=42,
    )
    report = epoch_dir / "validation.json"
    write_artifact(report, ExperimentReport(
        experiment_id=role, status="measured", branch=config.branch, protocol=protocol,
        product_model=identity, fusion=architecture.fusion, prediction_fingerprint=digest_json(scores),
        code_fingerprint="a" * 64, runtime={}, classification_metrics=classification_metrics(frozen, protocol, scores),
    ))
    saved = config.model_dump(mode="json")
    for key in ("source", "bundle", "cohort", "preprocessing"):
        del saved[key]
    del saved["detector_initialization"]["path"]
    del saved["validation"]["cohort"]
    group_metadata = {}
    if profile.group_verification:
        saved["group_verification"] = json.loads(profile.group_verification.read_bytes())["fingerprint"]
        group_metadata = {
            "dataset_fingerprint": cohort.input_fingerprint, "split_fingerprint": cohort.split_fingerprint,
            "seal_fingerprint": seal,
            "detector_initialization": {
                "format": "ict-torch-state-v1", "architecture": LAYOUTS["faster_rcnn"].architecture,
                "sha256": config.detector_initialization.sha256,
            },
        }
    write_json(folder / "run.json", {
        "schema_version": 1, "task": "product_classification", "status": "completed",
        "profile": saved, "validation_identity": frozen.identity.model_dump(mode="json"),
        "train_state_fingerprint": state.training_fingerprint, "preprocessing_fingerprint": state.fingerprint,
        "samples": counts, "architecture_fingerprint": identity.architecture_fingerprint, "completed_epochs": 30,
        "selected_checkpoint": {"epoch": epoch, "path": model.relative_to(folder).as_posix(), "sha256": file_sha(model)},
        "validation_report": {"path": report.relative_to(folder).as_posix(), "sha256": file_sha(report)},
        **group_metadata,
    })
    return folder


@pytest.mark.parametrize(("field", "value", "message"), [
    ("schema_version", True, "report.schema_version"),
    ("dataset", "other", "report.dataset"),
    ("samples", {}, "report.samples must be an array"),
    ("samples", [{"original_split": "train", "sample_id": "sample", "paths": {}}], "report.samples[0].hashes"),
    ("groups", None, "report.groups must be an array"),
    ("groups", [{"group_id": "g", "method": "source_day", "members": [{}]}], "report.groups[0].members"),
    ("cross_split_groups", {}, "report.cross_split_groups must be an array"),
    ("cross_split_groups", ["missing"], "report.cross_split_groups must list"),
])
def test_leakage_report_rejects_invalid_fields(field: str, value: object, message: str) -> None:
    report = {"schema_version": 1, "dataset": "aihub-smt-71900", "samples": [], "groups": [],
              "cross_split_groups": [], field: value}
    raw = json.dumps({"fingerprint": digest_json(report), "report": report}).encode()
    with pytest.raises(ValueError) as exc_info:
        analysis._load_leakage_report(raw)
    assert message in str(exc_info.value)


@pytest.mark.parametrize(("raw", "message"), [
    (b"{", "valid JSON"),
    (b"[]", "JSON object"),
    (b'{"report": {}}', "fingerprint"),
    (json.dumps({"fingerprint": "a" * 64, "report": []}).encode(), "report must be an object"),
])
def test_leakage_report_rejects_invalid_wrapper(raw: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analysis._load_leakage_report(raw)


@pytest.mark.parametrize("failure", ["count", "fingerprint", "validation_ids"])
def test_analysis_reports_split_mismatch(
    tmp_path: Path, profile: ProductTrainingConfig, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    path = _run(profile, tmp_path / "image", "image", 30)
    cohort = Cohort.load(profile.cohort)
    frozen_path = profile.validation.cohort
    frozen = read_artifact(frozen_path, FrozenValidation)

    if failure == "validation_ids":
        def mismatched_views(
            config: ProductTrainingConfig, scoped: Cohort, state: PreprocessingState, selection: FrozenValidation,
        ) -> tuple[analysis.MultimodalDataset, analysis.MultimodalDataset, dict[str, object]]:
            train, validation, counts = _views(config, scoped, state, selection)
            assert validation is not None
            validation.records = validation.records[:-1]
            return train, validation, counts

        monkeypatch.setattr(analysis, "_views", mismatched_views)
        message = "image: reconstructed Validation sample IDs differ from FrozenValidation"
    else:
        metadata = path / "run.json"
        saved = json.loads(metadata.read_bytes())
        if failure == "count":
            saved["samples"]["validation"]["candidates"] += 1
            split = "validation"
        else:
            saved["samples"]["train"]["sample_fingerprint"] = "0" * 64
            split = "train"
        metadata.write_text(json.dumps(saved), encoding="utf-8")
        message = f"image: reconstructed sample counts or sample fingerprints differ from run.json samples for {split}"

    with pytest.raises(ValueError, match=message):
        analysis._inspect_run("image", path, profile.source, profile.cohort, frozen_path, cohort, frozen)


def test_sensor_donors() -> None:
    ids = ("a", "b", "c", "d", "e", "f")
    groups = dict(zip(ids, ("X", "X", "X", "Y", "Y", ""), strict=True))
    within = analysis.sensor_donors(ids, groups, 7, within_manufacturer=True)
    overall = analysis.sensor_donors(ids, groups, 7, within_manufacturer=False)
    assert within == analysis.sensor_donors(ids[::-1], groups, 7, within_manufacturer=True)
    assert all(groups[donor] == groups[sid] and (donor != sid or sid == "f") for sid, donor in within.items())
    assert set(overall.values()) == set(ids) and all(sid != donor for sid, donor in overall.items())
    assert overall != within


@pytest.mark.parametrize("trained_image", [False, True])
def test_scoring_interventions(
    tmp_path: Path, profile: ProductTrainingConfig, monkeypatch: pytest.MonkeyPatch, trained_image: bool,
) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from ict_pipeline.multimodal import checkpoint, training_torch
    from ict_pipeline.multimodal.dataset import Batch
    from ict_pipeline.multimodal.model import ProductOutput

    path = _run(profile, tmp_path / "concat", "concat", 14)
    cohort = Cohort.load(profile.cohort)
    frozen = read_artifact(profile.validation.cohort, FrozenValidation)
    run = analysis._inspect_run("concat", path, profile.source, profile.cohort, profile.validation.cohort, cohort, frozen)
    batches: list[Batch] = []

    class FixtureModel:
        config = run.profile.architecture
        architecture_fingerprint = run.architecture_fingerprint
        image_encoder = SimpleNamespace(input_contract={})

        def to(self, device: str) -> "FixtureModel":
            assert device == "cpu"
            return self

        def eval(self) -> "FixtureModel":
            return self

        def branch_status(self, branch: str) -> str:
            return "trained" if branch == "paired" or (branch == "image" and trained_image) else "untrained"

        def __call__(self, batch: Batch) -> ProductOutput:
            batches.append(batch)
            logits = torch.zeros((len(batch.samples), 5))
            return ProductOutput("validation", tuple(row.sample_id for row in batch.samples),
                                 self.config.target_policy, self.config.output_names, logits, logits, logits,
                                 torch.tensor([image for image, _ in batch.modalities]),
                                 torch.tensor([sensor for _, sensor in batch.modalities]))

    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda *args, **kwargs: FixtureModel())
    # Import the trainer before patching so its module-level loader binding stays real.
    assert training_torch.load_checkpoint is not checkpoint.load_checkpoint
    monkeypatch.setattr(analysis, "resolve_device", lambda *args: "cpu")
    a, b = frozen.identity.sample_ids
    cache = tmp_path / "cache"
    options = (run, "cpu", 2, {"global_shuffle": {a: b, b: a}}, lambda _: lambda *_: None, cache)

    def interrupt_after_commit(done: int, total: int | None) -> None:
        if done == total:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        analysis.score_run(*options[:4], lambda _: interrupt_after_commit, cache)
    initial_calls = len(batches)
    scores, skipped = analysis.score_run(*options)
    assert len(batches) == initial_calls
    assert set(scores["original"]) == set(scores["global_shuffle"]) == {a, b}
    baseline, shuffled = batches[:2]
    for original, changed, donor in zip(baseline.samples, shuffled.samples, baseline.samples[::-1], strict=True):
        assert changed.image is original.image and changed.original_targets == original.original_targets
        assert changed.sensor == donor.sensor
    if trained_image:
        assert not skipped and set(scores["sensor_removed"]) == {a, b}
        assert all(row.sensor is None for row in batches[2].samples)
    else:
        assert "sensor_removed" in skipped and len(batches) == 2
    next(cache.glob("*/*.json")).write_text('{"scores": {}, "fingerprint": ""}', encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint batch is corrupt"):
        analysis.score_run(*options)
