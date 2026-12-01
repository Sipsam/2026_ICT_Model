from pathlib import Path

import pytest

from ict_pipeline.pipeline.store import RunStore, digest_json
from ict_pipeline.reporting import metadata


STAMP = "2026-01-01T00:00:00+00:00"


def save_evaluation(root: Path, run_id: str, model: str, split: str, metric: float) -> Path:
    dataset = {"split": split, "role": "evaluation", "image_count": 2,
               "image_fingerprint": split + "-images", "annotation_fingerprint": "sha"}
    protocol = {"configuration": {"image_size": 64}, "ap": "COCO"}
    code = {"evaluate.py": "sha"}
    entry = {"model": model, "checkpoint": {"path": f"{model}/best.pt", "fingerprint": "sha"}}
    request = {"dataset": dataset, "protocol": protocol, "code": code, "models": [entry]}
    identity = digest_json(request)
    store = RunStore(root, run_id)
    with store.lock():
        store.write_json("evaluation.json", {"request_fingerprint": identity, **request})
        result = {
            **entry, "schema_version": 1, "status": "completed", "finished_at": STAMP,
            "request_fingerprint": identity, "model_index": 1, "dataset": dataset, "protocol": protocol,
            "code_fingerprints": code, "python": "3.11", "libraries": {"torch": "fake"},
            "metrics": {"map50": metric, "map50_95": 0, "per_class": {"scratch": {"ap": None}}},
            "speed": {"hardware": {"cpu": "fake", "device": "cpu"}, "fps": 2, "latency_ms": {"p95": 500}},
        }
        store.write_json(f"01-{model}.json", {"fingerprint": digest_json(result), "result": result})
    return store.directory


def test_runtime_snapshot_preserves_git_and_package_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commit = "b" * 40

    def git(command: list[str]) -> tuple[str, str]:
        assert command == ["git", "-C", str(tmp_path), "rev-parse", "--verify", "HEAD"]
        return "available", commit

    monkeypatch.setattr(metadata, "run_probe", git)
    snapshot = metadata.runtime_snapshot(tmp_path, ("nonexistent-ict-fixture-package",))
    assert snapshot["git_commit"] == commit
    assert snapshot["python"]["version"]
    assert snapshot["os"]["os"]
    assert snapshot["hardware"]["resources"]["cpu_model"] == "Fixture CPU"
    assert snapshot["packages"]["ict-pipeline"]
    assert snapshot["packages"]["nonexistent-ict-fixture-package"] is None
