"""Content-addressed, Workspace-referenced Architecture D bundles."""

import json
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import JsonValue

from ..config.settings import ResourceSettings
from ..data.preprocessing.console import fresh_output
from ..evaluation.prepared import _code_files, model_score_contract
from ..models.registry import REGISTRY
from ..workspace import Workspace, atomic_write_json, digest_json
from .contracts import Contract, SchemaVersion, VisualError
from .visual import VisualInspector, verify_visual_composition
from .visual_config import SHA256, VisualConfig

MAX_MANIFEST_BYTES = 1024 * 1024
BUNDLE_ROOT = "outputs/bundles"


class BundleManifest(Contract):
    schema_version: SchemaVersion
    bundle_id: SHA256
    engine: Literal["architecture-d-visual-v1"] = "architecture-d-visual-v1"
    storage: Literal["workspace_reference"] = "workspace_reference"
    engine_code: dict[str, SHA256]
    config: VisualConfig
    components: dict[str, dict[str, JsonValue]]
    exposure: dict[str, JsonValue]
    fusion_identity: SHA256
    profile_identity: SHA256
    research_only: Literal[True] = True
    deployment_eligible: Literal[False] = False
    redistribution_verified: Literal[False] = False


def _describe(config: VisualConfig, verified) -> BundleManifest:
    sources, bindings, exposure = verified
    components = {}
    for family, reference in (("detection", config.detector), ("classification", config.classifier),
                              ("anomaly", config.anomaly)):
        source = sources[family]
        model, score = model_score_contract(source, reference.run, config.fusion.detection_raw_floor)
        backend = REGISTRY[source.name]
        contract = source.metadata["contract"]
        initialization = contract["initialization"]
        training_libraries = contract["model"].get("libraries") or contract["runtime"]["libraries"]
        components[family] = {
            **model, "run": reference.run, "run_id": source.run.name, "run_json_sha256": source.run_sha256,
            "scale": contract["model"].get("scale"), "encoder": contract["model"].get("encoder"),
            "task": score["task"], "class_order": score["class_order"], "score_contract": score,
            "runtime": {"extra": backend.extra, "devices": list(backend.devices),
                        "training_libraries": training_libraries},
            "license": {"backend": backend.license,
                        "initialization": initialization.get("license") if isinstance(initialization, dict) else None},
            **bindings[family].record(),
        }
    # Normalize native enums and tuples using the same JSON representation as
    # the saved manifest before validating its nested JSON fields.
    manifest = BundleManifest.model_validate_json(json.dumps({
        "schema_version": 1, "bundle_id": "0" * 64, "config": config.model_dump(mode="json"),
        "components": components, "exposure": exposure, "engine_code": _engine_code(),
        "fusion_identity": digest_json(config.fusion.model_dump(mode="json")),
        "profile_identity": digest_json(config.profile.model_dump(mode="json")),
    }, allow_nan=False))
    return manifest.model_copy(update={"bundle_id": _identity(manifest)})


def _identity(manifest: BundleManifest) -> str:
    return digest_json(manifest.model_dump(mode="json", exclude={"bundle_id"}))


def _engine_code() -> dict[str, str]:
    return _code_files([
        "inspection/visual.py", "inspection/visual_artifacts.py", "inspection/visual_config.py",
        "inspection/visual_geometry.py", "inspection/service.py", "evaluation/roi_binding.py",
        "evaluation/composition.py", "evaluation/composition_metrics.py",
        "evaluation/composition_fit.py", "evaluation/prepared_calibration.py",
    ])


def _prepare(workspace: Workspace, config: VisualConfig):
    updates = {}
    for name, checkpoint in (("detector", "best"), ("classifier", "best"), ("anomaly", "last")):
        reference = getattr(config, name)
        if name == "anomaly" and reference.checkpoint not in (None, "last"):
            raise VisualError("unsupported_checkpoint", "artifact_verification")
        updates[name] = reference.model_copy(update={"checkpoint": reference.checkpoint or checkpoint})
    config = config.model_copy(update=updates)
    verified = verify_visual_composition(workspace, config)
    return _describe(config, verified), verified


def _manifest_path(workspace: Workspace, reference: str) -> Path:
    parts = workspace.relative_parts(reference)
    if parts[:2] != ["outputs", "bundles"] or len(parts) != 4 or parts[-1] != "bundle.json":
        raise VisualError("invalid_bundle_reference", "bundle")
    return workspace.path(reference)


def verify_bundle(workspace: Workspace, reference: str, expected_id: str | None = None):
    try:
        path = _manifest_path(workspace, reference)
        if not path.is_file():
            if path.exists():
                raise ValueError
            raise FileNotFoundError
        with path.open("rb") as stream:
            data = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(data) > MAX_MANIFEST_BYTES:
            raise ValueError
        manifest = BundleManifest.model_validate_json(data)
    except FileNotFoundError:
        raise VisualError("bundle_missing", "bundle") from None
    except (OSError, ValueError):
        raise VisualError("incompatible_bundle", "bundle") from None
    if (manifest.bundle_id != _identity(manifest) or manifest.bundle_id != path.parent.name
            or (expected_id is not None and manifest.bundle_id != expected_id)):
        raise VisualError("bundle_identity_mismatch", "bundle")
    if manifest.engine_code != _engine_code():
        raise VisualError("bundle_engine_incompatible", "bundle")
    current, verified = _prepare(workspace, manifest.config)
    if current != manifest:
        raise VisualError("bundle_contract_mismatch", "bundle")
    return manifest, verified


def export_bundle(
    workspace: Workspace, config: VisualConfig, resources: ResourceSettings,
) -> tuple[str, BundleManifest]:
    started = perf_counter()
    manifest, verified = _prepare(workspace, config)
    folder = f"{BUNDLE_ROOT}/{manifest.bundle_id}"
    reference = f"{folder}/bundle.json"
    target = workspace.path(folder, writable=True)
    if not target.exists():
        # The real loaders check native checkpoint structure and preprocessing
        # compatibility before the manifest becomes a published artifact.
        VisualInspector.from_verified(manifest.config, resources, verified, started=started)
        try:
            with fresh_output(target, workspace.path(config.draft)) as working:
                staged = working / "bundle.json"
                atomic_write_json(staged, manifest.model_dump(mode="json"))
                if staged.stat().st_size > MAX_MANIFEST_BYTES:
                    raise VisualError("bundle_manifest_too_large", "bundle")
        except (OSError, ValueError):
            if not target.is_dir():
                raise
            # A simultaneous writer may have published the same identity.
        else:
            return reference, manifest
    saved, _ = verify_bundle(workspace, reference, manifest.bundle_id)
    return reference, saved


def load_bundle(workspace: Workspace, reference: str, resources: ResourceSettings, expected_id: str | None = None):
    started = perf_counter()
    manifest, verified = verify_bundle(workspace, reference, expected_id)
    inspector = VisualInspector.from_verified(manifest.config, resources, verified, started=started)
    return manifest, inspector
