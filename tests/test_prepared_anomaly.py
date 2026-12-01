"""Official Anomalib CPU execution, offline checkpoint recovery and ROI contracts."""

import json
import logging
import random
from hashlib import file_digest

import pytest

from ict_pipeline.models.contracts import TrainingError
from ict_pipeline.models.registry import AnomalyModel
from ict_pipeline.workspace import fingerprint_path

from test_roi_classification import cpu, independent_evaluation, prepared, run_cli, run_record


def _profile(name, path):
    from PIL import Image

    common = "normal_cohort: supplier_normal_research_training\n"
    if name == AnomalyModel.PATCHCORE:
        return common + "image_size: 64\ncoreset_ratio: 0.25\nneighbors: 3\n"
    if name == AnomalyModel.DINOMALY:
        return common + "image_size: 56\nscale: small\nepochs: 2\n"

    import torch
    from anomalib.models import EfficientAd

    model = EfficientAd(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
    checkpoint = path / "synthetic-teacher.pt"
    torch.save(model.model.teacher.state_dict(), checkpoint)
    with checkpoint.open("rb") as stream:
        pin = file_digest(stream, "sha256").hexdigest()
    auxiliary = path / "synthetic-aux"
    (auxiliary / "fixture").mkdir(parents=True)
    Image.effect_noise((128, 128), 55).convert("RGB").save(auxiliary / "fixture" / "noise.png")
    return common + f"""epochs: 2
checkpoint:
  source: synthetic-teacher.pt
  origin: synthetic-test-fixture
  revision: test-v1
  sha256: {pin}
  license: Synthetic fixture
  architecture: pretrained_teacher_small
  library_version: '2.6.2'
  format: state_dict
auxiliary:
  source: synthetic-aux
  sha256: {fingerprint_path(auxiliary)}
  provenance: synthetic-test-fixture
  license: Synthetic fixture
"""


@pytest.mark.cpu_anomaly
@pytest.mark.parametrize("name", tuple(AnomalyModel))
def test_official_anomaly_cli_reload(prepared, cpu, monkeypatch, name):
    import numpy as np
    from PIL import Image
    import torch
    from typer.testing import CliRunner

    pytest.importorskip("anomalib")
    from ict_pipeline.cli import app
    from ict_pipeline.models.anomaly import training
    from ict_pipeline.models.anomaly.prediction import load_predictor

    def offline(*args, **kwargs):
        raise AssertionError("Anomaly execution attempted a download.")

    monkeypatch.setattr(torch.hub, "download_url_to_file", offline)
    import socket
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(training, "failure_message", lambda error, backend: f"{type(error).__name__}: {error}")
    original_validate = training.validate
    observed = {}
    _, crop = next(prepared.anomaly_view("normal_research_validation"))
    with Image.open(crop) as image:
        roi = image.copy()

    def capture(predictor, loader, budget):
        observed["prediction"] = predictor.predict(roi, "fixture")
        return original_validate(predictor, loader, budget)

    monkeypatch.setattr(training, "validate", capture)
    profile = _profile(name, prepared.workspace.root)
    gradient = name != AnomalyModel.PATCHCORE
    before = fingerprint_path(prepared.workspace.root / "data")
    rng = torch.get_rng_state()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    root_logger = logging.getLogger()
    logging_state = root_logger.level, tuple(root_logger.handlers)
    image_open, torch_load = Image.open, torch.load
    result = run_cli(prepared, name, profile, runs="runs/anomaly", accumulation=1,
                     extra=("--stop-after-epoch", "1") if gradient else (), batch_size=1)
    assert result.exit_code == 0, result.output
    run, metadata = run_record(prepared, "runs/anomaly")
    if gradient:
        assert metadata["status"] == "interrupted"
        result = run_cli(prepared, name, profile, stage="resume", runs="runs/resumed", accumulation=1,
                         extra=("--resume-from", str(run)), batch_size=1)
        assert result.exit_code == 0, result.output
        run, resumed = run_record(prepared, "runs/resumed")
        assert resumed["history"][0] == metadata["history"][0]
        assert resumed["history"][-1]["effective"]["optimizer_steps"] >= 1
        assert resumed["history"][-1]["effective"]["loss"]["loss"] > 0
        metadata = resumed
    else:
        assert metadata["parameters"]["trainable"] == 0
        assert metadata["history"][0]["effective"]["memory_bank_size"] >= 3
    assert metadata["status"] == "completed"
    assert metadata["validation_metrics"]["research_pooled"]["auroc"] is not None
    assert metadata["validation_metrics"]["cohorts"]["unseen_defect_evaluation"]["count"] == 0
    pin = metadata["checkpoints"]["last"]["sha256"]
    predictor = load_predictor(run, expected_sha256=pin)
    prediction = predictor.predict(roi, "fixture")
    expected = observed["prediction"]
    assert prediction.raw_score == pytest.approx(expected.raw_score, abs=1e-7)
    torch.testing.assert_close(prediction.raw_map, expected.raw_map)
    assert prediction.transform.original_size == roi.size
    assert prediction.map_in_original_roi().shape == (roi.height, roi.width)
    assert prediction.transform.to_original(*prediction.transform.to_input(1.25, 3.75)) == pytest.approx((1.25, 3.75))
    assert prediction.transform.padding == (0, 0, 0, 0)
    with pytest.raises(TrainingError, match="RGB"):
        predictor.predict(roi.convert("L"), "fixture")
    with pytest.raises(TrainingError, match="SHA-256 pin"):
        load_predictor(run, expected_sha256="0" * 64)
    assert torch.equal(torch.get_rng_state(), rng)
    assert random.getstate() == python_rng
    current_numpy = np.random.get_state()
    assert np.array_equal(current_numpy[1], numpy_rng[1]) and current_numpy[2:] == numpy_rng[2:]
    assert (root_logger.level, tuple(root_logger.handlers)) == logging_state
    assert Image.open is image_open and torch.load is torch_load
    assert fingerprint_path(prepared.workspace.root / "data") == before
    assert not list(run.rglob("*.partial"))

    if name == AnomalyModel.PATCHCORE:
        evaluated = independent_evaluation(prepared, run, metadata)
        assert evaluated["model"]["checkpoint"] == "last"
        assert evaluated["metrics"]["all_eligible_vs_normal"]["auroc"] == pytest.approx(
            metadata["validation_metrics"]["research_pooled"]["auroc"])
        result = CliRunner().invoke(app, ["anomaly", str(crop), "--run", str(run), "--roi-id", "fixture",
                                          "--expected-sha256", pin])
        assert result.exit_code == 0, result.output
        report = json.loads(result.stdout)
        assert report["roi_id"] == "fixture" and report["raw_score"] == pytest.approx(prediction.raw_score)
        artifact = run / metadata["checkpoints"]["last"]["path"]
        record = run / "run.json"
        original = record.read_bytes()
        metadata["checkpoints"]["last"]["path"] = "../untrusted.pt"
        record.write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(TrainingError, match="incompatible"):
            load_predictor(run)
        record.write_bytes(original)
        with artifact.open("ab") as stream:
            stream.write(b"corrupt")
        with pytest.raises(TrainingError, match="fingerprint"):
            load_predictor(run)


def test_anomaly_cohorts_and_failed_run(prepared, cpu):
    from ict_pipeline.data.model import DataError
    from ict_pipeline.models.anomaly.data import select_cohorts

    train, val, counts = select_cohorts(prepared, "supplier_normal_research_training", (None, None))
    assert {sample.source.object_state for sample in train} == {"normal"}
    assert {sample.source.object_state for sample in val} == {"normal", "defect"}
    assert {sample.source.image_id for sample in train}.isdisjoint(sample.source.image_id for sample in val)
    assert {sample.source.group_id for sample in train}.isdisjoint(sample.source.group_id for sample in val)
    assert train[0].crop == next(prepared.anomaly_view("supplier_normal_research_training"))[1]
    assert counts["out_of_domain_evaluation"]["available"] == 0
    with pytest.raises(DataError, match="No eligible normal"):
        select_cohorts(prepared, "verified_normal_training", (None, None))
    pytest.importorskip("anomalib")
    result = run_cli(prepared, "patchcore", "image_size: 64\n", accumulation=1, runs="runs/failed")
    assert result.exit_code == 1 and "No eligible normal" in result.output
    _, record = run_record(prepared, "runs/failed")
    assert record["status"] == "failed" and record["checkpoints"] == {}
    result = run_cli(prepared, "patchcore", "normal_cohort: supplier_normal_research_training\n",
                     accumulation=1, runs="runs/identity", extra=("--expected-id", "0" * 64))
    assert result.exit_code == 1 and "identity" in result.output.lower()
    _, mismatch = run_record(prepared, "runs/identity")
    assert mismatch["status"] == "failed" and mismatch["checkpoints"] == {}


@pytest.mark.cpu_anomaly
def test_patchcore_bounded_coreset_keeps_every_shard(cpu):
    pytest.importorskip("anomalib")
    from ict_pipeline.models.anomaly.adapter import PatchCore, isolated_seed
    from ict_pipeline.models.anomaly.config import AnomalyConfig, encoder_id

    model = AnomalyModel.PATCHCORE
    config = AnomalyConfig(image_size=64, coreset_ratio=0.25, coreset_shard_batches=2, neighbors=3).resolved(model)
    adapter = PatchCore()
    loader = cpu.utils.data.DataLoader([{"image": cpu.rand(3, 64, 64)} for _ in range(5)], batch_size=1)
    with isolated_seed(42):
        module = adapter.build(config, encoder_id(model, config))
        progress = []
        result = adapter.fit(module, loader, "cpu", lambda *args: None, lambda *args: progress.append(args),
                             shard_batches=config.coreset_shard_batches)

    assert result["coreset_shards"] == 3
    assert result["feature_rows"] == 320
    assert result["memory_bank_size"] == 80
    assert not module.model.embedding_store
    assert progress[-1] == ("PatchCore coreset fit", 3, 3)
    assert cpu.isfinite(adapter.predict(module.eval(), next(iter(loader))["image"]).pred_score).all()


@pytest.mark.cpu_anomaly
@pytest.mark.parametrize("order", [("anomaly", "yolo"), ("yolo", "anomaly")])
def test_backend_import_order_in_fresh_process(order):
    import importlib.util
    import subprocess
    import sys

    if not all(importlib.util.find_spec(name) for name in ("anomalib", "ultralytics", "torch")):
        pytest.skip("Requires both pinned model backends.")
    script = """
import io
import logging
import random
import sys
from ict_pipeline.cli import app
from typer.testing import CliRunner
assert CliRunner().invoke(app, ["data", "--help"]).exit_code == 0
assert not any(name in sys.modules for name in ("torch", "anomalib", "ultralytics", "lightning"))
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
root = logging.getLogger()
original = (Image.open, torch.load, torch.save, root.level, tuple(root.handlers))
from ict_pipeline.models.anomaly.adapter import isolated_seed
from ict_pipeline.models.detection.yolo26 import load_backend
for name in sys.argv[1:]:
    if name == "anomaly":
        serialization_globals = set(torch.serialization.get_safe_globals())
        with isolated_seed(0):
            from anomalib.models import Patchcore, EfficientAd, Dinomaly
        assert set(torch.serialization.get_safe_globals()) == serialization_globals
    else:
        load_backend()
    assert original == (Image.open, torch.load, torch.save, root.level, tuple(root.handlers))
    try:
        Image.open(io.BytesIO(b"invalid RGB PNG"))
    except UnidentifiedImageError:
        pass
    else:
        raise AssertionError("Invalid image unexpectedly decoded")
    stream = io.BytesIO()
    torch.save({"tensor": torch.ones(1)}, stream)
    stream.seek(0)
    assert torch.equal(torch.load(stream, weights_only=True)["tensor"], torch.ones(1))
torch_rng, python_rng, numpy_rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
try:
    with isolated_seed(77):
        torch.rand(1)
        random.random()
        np.random.rand(1)
        raise RuntimeError("fixture")
except RuntimeError:
    pass
assert torch.equal(torch.get_rng_state(), torch_rng)
assert random.getstate() == python_rng
assert np.array_equal(np.random.get_state()[1], numpy_rng[1])
"""
    result = subprocess.run([sys.executable, "-c", script, *order], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
