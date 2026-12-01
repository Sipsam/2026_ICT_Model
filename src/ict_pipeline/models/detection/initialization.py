"""Offline transfer from the pinned detector's original prediction layout."""

import pickle
from pathlib import Path
from urllib.parse import urlsplit

import torch

from ...config.settings import is_filesystem_path
from ...training_storage import guard_training_write
from ..contracts import TrainingError
from ..pretrained_assets import assets
from ..registry import DetectionModel
from ..weights import VerifiedWeights, _verified_copy


def trained_state(training, classes: int) -> dict:
    request = training.request
    spec = request.config.checkpoint
    model = training.metadata["model"]
    if (spec.architecture != model["architecture"] or spec.library_version != model["backend_version"]
            or spec.source_classes not in (None, classes) or not is_filesystem_path(spec.source)):
        raise TrainingError("Initialization must match the selected detector, scale, version and source head.")
    origin = urlsplit(spec.origin)
    if "://" in spec.origin and (origin.scheme != "https" or not origin.hostname or origin.username):
        raise TrainingError("Use a provider identifier or a public HTTPS checkpoint origin.")
    source = Path(spec.source)
    if source.drive and not source.is_absolute():
        raise TrainingError("Use a checkpoint path independent of the current drive directory.")
    source = (request.profile_directory / source).resolve()
    request.credentials.protect_path(str(source), "Resolved detection weight path")
    if not source.is_file():
        raise TrainingError("The pinned detector checkpoint is missing from the local cache.")
    if spec.trusted_pickle and not any(
        asset["model"] == request.model and asset["scale"] == request.config.scale
        and asset["publisher_fingerprint"] == f"sha256:{spec.sha256}" for asset in assets().values()
    ):
        raise TrainingError("YOLO26 native pickle requires the published SHA-256 of the selected official release.")
    guard_training_write(training.store.directory, source.stat().st_size)
    with _verified_copy(VerifiedWeights(source, spec, classes), training.store.directory) as path:
        try:
            if spec.format == "safetensors":
                from safetensors.torch import load_file

                state = load_file(path, device="cpu")
            elif spec.trusted_pickle:
                from ultralytics.nn.tasks import DetectionModel as NativeYOLO

                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                native = checkpoint.get("ema")
                if native is None:
                    native = checkpoint.get("model")
                # Release weights can disable end-to-end inference while retaining both training heads.
                # Strict tensor transfer below checks both heads against the selected architecture.
                if (type(native) is not NativeYOLO or native.yaml.get("scale") != request.config.scale
                        or native.yaml.get("nc") != classes or native.yaml.get("end2end") is not True):
                    raise TrainingError("Expected the official end-to-end YOLO26 detection layout.")
                state = native.state_dict()
            elif request.model == DetectionModel.RF_DETR:
                from rfdetr.utilities.io import _safe_torch_load

                state = _safe_torch_load(path, trust=False)["model"]
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
        except (ImportError, AttributeError, OSError, ValueError, RuntimeError, EOFError, TypeError, KeyError,
                pickle.UnpicklingError):
            raise TrainingError("Cannot decode the pinned detector checkpoint using its declared format.") from None
    if not isinstance(state, dict):
        raise TrainingError("The pinned detector checkpoint must contain a named tensor state.")
    return state


def transfer(state, reference, target, reset_prefixes, metadata, *, default_buffers: tuple[str, ...] = ()) -> None:
    expected, initialized = reference.state_dict(), target.state_dict()
    reset = {key for key in initialized if key.startswith(reset_prefixes)}
    if not reset or expected.keys() != initialized.keys():
        raise TrainingError("The detector source and target layouts do not have the expected prediction heads.")
    missing = expected.keys() - state.keys()
    unexpected = state.keys() - expected.keys()
    defaulted = missing.intersection(default_buffers)
    retained = initialized.keys() - reset - defaulted
    incompatible = [
        key for key in expected.keys() & state.keys()
        if not isinstance(state[key], torch.Tensor) or state[key].shape != expected[key].shape
        or state[key].layout != torch.strided
        or (state[key].dtype != expected[key].dtype and not (
            state[key].is_floating_point() and expected[key].is_floating_point()))
        or not state[key].isfinite().all()
        or (key in retained and state[key].shape != initialized[key].shape)
    ]
    metadata["weight_transfer"] = {
        "loaded_tensors": len(retained), "reset_keys": sorted(reset), "missing_keys": sorted(missing),
        "unexpected_keys": sorted(map(str, unexpected)), "incompatible_keys": sorted(incompatible),
    }
    if defaulted:
        metadata["weight_transfer"]["defaulted_buffers"] = sorted(defaulted)
    if missing - defaulted or unexpected or incompatible:
        metadata["weight_transfer"]["loaded_tensors"] = 0
        raise TrainingError("Pinned detector tensors do not match the selected architecture and source head.")
    target.load_state_dict({key: state[key] if key in retained else initialized[key] for key in initialized}, strict=True)
