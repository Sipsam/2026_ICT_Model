"""Classification run metadata and verified tensor checkpoint access."""

import json
from pathlib import Path

from ...pipeline.store import RunStore
from ...workspace import Workspace, validate_run_id
from ..checkpoint import copy_verified as copy_verified, load_verified as load_verified, publish as publish
from ..contracts import TrainingError
from ..registry import REGISTRY, ClassificationBackend, ClassificationModel


def backend_for(name: ClassificationModel) -> ClassificationBackend:
    backend = REGISTRY[name]
    assert isinstance(backend, ClassificationBackend)
    return backend


def model_record(name: ClassificationModel, backend: ClassificationBackend, libraries: dict[str, str]) -> dict:
    return {
        "id": str(name), "family": backend.family, "architecture": backend.architecture, "scale": backend.scale,
        "backend": backend.library, "backend_version": libraries[backend.library], "weight_id": backend.weight_id,
        "pooling": "class_token" if name == ClassificationModel.DINOV3 else "global_average",
    }


def read_run(run: Path) -> dict:
    try:
        run = run.absolute()
        validate_run_id(run.name)
        store = RunStore(run.parent, run.name)
        with store.inspect() as active:
            if active:
                raise TrainingError("The source classification run is active.")
            metadata = json.loads(Workspace(run).path("run.json").read_bytes())
        if (
            metadata["schema_version"] != 1 or metadata["run_id"] != run.name
            or metadata["checkpoint_format"] != backend_for(ClassificationModel(metadata["model"]["id"])).checkpoint_format
        ):
            raise ValueError
        return metadata
    except (OSError, ValueError, TypeError, KeyError):
        raise TrainingError("Invalid or unreadable classification run metadata.") from None
