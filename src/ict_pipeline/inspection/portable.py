"""Artifact verification and export for dataset-independent visual inspection."""

import hashlib
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile, disk_usage
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from ..data.prepared_dataset import DetectionMode
from ..data.preprocessing.console import fresh_output
from ..evaluation.prepared import _code_files
from ..pipeline.store import RunStore
from ..workspace import Workspace, digest_json, is_link, json_artifact_bytes
from .bundle import MAX_MANIFEST_BYTES, _engine_code, verify_bundle
from .contracts import Contract, SchemaVersion, VisualError
from .visual_config import SHA256, FusionPolicy, InspectionProfile

PORTABLE_ROOT = "outputs/portable-bundles"
MANIFEST = "portable.json"
RECEIPT = "source-verification.json"
USAGE = "RESEARCH-USAGE.md"
SUMS = "SHA256SUMS.txt"
MAX_ARCHIVE_BYTES = 8 * 1024**3
MAX_FILES = 64
MODELS = {"detection": "rf_detr", "classification": "convnextv2_tiny", "anomaly": "patchcore"}
BUILDS = {
    ("Windows", "AMD64", "cpu", None): "cpu",
    ("Linux", "x86_64", "cuda", "12.6"): "cu126",
    ("Linux", "x86_64", "cpu", "12.6"): "cu126",
}
OPERATORS = ("torchvision::nms", "torchvision::roi_align")


class PortableError(VisualError):
    def __init__(self, code: str):
        super().__init__(code, "portable_bundle")


class FileRecord(Contract):
    bytes: int = Field(gt=0, le=MAX_ARCHIVE_BYTES)
    sha256: SHA256


class RuntimeProfile(Contract):
    system: Literal["Windows", "Linux"]
    machine: Literal["AMD64", "x86_64"]
    python: Annotated[str, Field(pattern=r"^3\.11\.\d+$")]
    device: Literal["cpu", "cuda"]
    precision: Literal["fp32"] = "fp32"
    libraries: dict[str, str]
    cuda_build: str | None = None
    cuda_name: str | None = None
    cuda_capability: tuple[int, int] | None = None
    operators: tuple[str, ...] = OPERATORS

    @model_validator(mode="after")
    def check_build(self):
        tag = BUILDS.get((self.system, self.machine, self.device, self.cuda_build))
        if (tag is None or self.libraries.get("torch") != f"2.9.1+{tag}"
                or self.libraries.get("torchvision") != f"0.24.1+{tag}" or self.operators != OPERATORS
                or (self.device == "cuda" and (not self.cuda_name or not self.cuda_capability))
                or (self.device == "cpu" and (self.cuda_name is not None or self.cuda_capability is not None))):
            raise ValueError("Unsupported portable runtime profile.")
        return self


class PortableSource(Contract):
    bundle_id: SHA256
    manifest_sha256: SHA256
    dataset_identity: SHA256
    development_protocol_identity: SHA256
    exposure_fingerprint: SHA256


class PortableDetector(Contract):
    task: DetectionMode
    sha256: SHA256


class PortableConfig(Contract):
    dataset_identity: SHA256
    development_protocol_identity: SHA256
    detector: PortableDetector
    fusion: FusionPolicy
    profile: InspectionProfile


class PortableManifest(Contract):
    kind: Literal["ict-portable-inference"] = "ict-portable-inference"
    schema_version: SchemaVersion = 1
    portable_id: SHA256
    source: PortableSource
    config: PortableConfig
    engine: Literal["architecture-d-visual-v1"] = "architecture-d-visual-v1"
    engine_code: dict[str, SHA256]
    profile_identity: SHA256
    fusion_identity: SHA256
    components: dict[str, dict[str, JsonValue]]
    files: dict[str, FileRecord] = Field(max_length=MAX_FILES - 2)
    runtime_profiles: tuple[RuntimeProfile, ...] = Field(min_length=1, max_length=8)
    research_only: Literal[True] = True
    deployment_eligible: Literal[False] = False
    redistribution_verified: Literal[False] = False

    @property
    def bundle_id(self) -> str:
        return self.portable_id

    @property
    def exposure(self) -> dict:
        return {"shared_protocol_verified": True, "independent_system_evaluation": False,
                "source_research_bundle_id": self.source.bundle_id,
                "source_exposure_fingerprint": self.source.exposure_fingerprint}


def identity(manifest: PortableManifest) -> str:
    return digest_json(manifest.model_dump(mode="json", exclude={"portable_id"}))


def engine_code() -> dict[str, str]:
    return {**_engine_code(), **_code_files([
        "inspection/portable.py", "inspection/portable_predictors.py", "models/checkpoint.py",
        "models/registry.py", "models/detection/rf_detr.py", "models/detection/prediction.py",
        "models/detection/config.py", "models/detection/data.py", "models/roi/config.py",
        "models/roi/prediction.py", "models/roi/adapter.py", "models/roi/checkpoint.py",
        "models/roi/data.py", "models/anomaly/config.py", "models/anomaly/prediction.py",
        "models/anomaly/adapter.py", "models/anomaly/data.py", "data/prepared_dataset.py",
        "evaluation/prepared.py", "evaluation/prepared_population.py",
    ])}


def file_record(path: Path) -> FileRecord:
    before = path.lstat()
    if is_link(before) or not stat.S_ISREG(before.st_mode):
        raise PortableError("unsafe_portable_file")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.lstat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
    ):
        raise PortableError("portable_file_changed")
    return FileRecord(bytes=before.st_size, sha256=sha)


def read_manifest(raw: bytes, expected_id: str | None) -> PortableManifest:
    if expected_id is None:
        raise PortableError("portable_bundle_pin_required")
    try:
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError
        manifest = PortableManifest.model_validate_json(raw)
        if manifest.portable_id != expected_id or manifest.portable_id != identity(manifest):
            raise PortableError("portable_bundle_identity_mismatch")
        if manifest.engine_code != engine_code():
            raise PortableError("portable_engine_incompatible")
        if (manifest.fusion_identity != digest_json(manifest.config.fusion.model_dump(mode="json"))
                or manifest.profile_identity != digest_json(manifest.config.profile.model_dump(mode="json"))
                or manifest.config.dataset_identity != manifest.source.dataset_identity
                or manifest.config.development_protocol_identity != manifest.source.development_protocol_identity
                or set(manifest.components) != set(MODELS)):
            raise ValueError
        expected = {RECEIPT, USAGE}
        for family, model_id in MODELS.items():
            component = manifest.components[family]
            record = FileRecord.model_validate(component["file"])
            path, epoch = component["reference"], component["epoch"]
            Workspace.relative_parts(path)
            if (type(epoch) is not int or epoch < 1 or component["id"] != model_id
                    or component["family"] != family
                    or path != f"models/{family}/checkpoints/epoch-{epoch:06d}.pt"
                    or record != manifest.files[path] or record.sha256 != component["sha256"]
                    or component["score_contract"]["class_order"] != component["class_order"]
                    or component["score_contract"]["model"]["sha256"] != record.sha256):
                raise ValueError
            expected.update((path, f"models/{family}/runtime.json"))
        detector = manifest.components["detection"]
        if (manifest.config.detector.sha256 != detector["sha256"]
                or manifest.config.detector.task != detector["task"]
                or sum(record.bytes for record in manifest.files.values()) > MAX_ARCHIVE_BYTES
                or set(manifest.files) != expected):
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise PortableError("invalid_portable_manifest") from None
    return manifest


def checksums(manifest: PortableManifest, raw: bytes) -> bytes:
    rows = {path: record.sha256 for path, record in manifest.files.items()}
    rows[MANIFEST] = hashlib.sha256(raw).hexdigest()
    return "".join(f"{sha}  {name}\n" for name, sha in sorted(rows.items())).encode()


def read_small(path: Path) -> bytes:
    info = path.lstat()
    if is_link(info) or not stat.S_ISREG(info.st_mode):
        raise PortableError("unsafe_portable_file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise PortableError("portable_metadata_size_exceeded")
    return raw


def verify_portable(root: Path, expected_id: str | None) -> PortableManifest:
    if expected_id is None:
        raise PortableError("portable_bundle_pin_required")
    try:
        root_info = root.lstat()
        if is_link(root_info) or not stat.S_ISDIR(root_info.st_mode):
            raise PortableError("unsafe_portable_file")
        ws = Workspace(root)
        raw = read_small(ws.path(MANIFEST))
        manifest = read_manifest(raw, expected_id)
        expected = {MANIFEST, SUMS, *manifest.files}
        directories = {parent.as_posix() for name in expected for parent in Path(name).parents} - {"."}
        for folder, subdirs, names in os.walk(root, followlinks=False):
            for name in subdirs + names:
                child = Path(folder) / name
                relative = child.relative_to(root).as_posix()
                info = child.lstat()
                allowed = (relative in directories and stat.S_ISDIR(info.st_mode)) if name in subdirs else (
                    relative in expected and stat.S_ISREG(info.st_mode))
                if is_link(info) or not allowed:
                    raise PortableError("unexpected_portable_file")
        for name, record in manifest.files.items():
            if file_record(ws.path(name)) != record:
                raise PortableError("portable_file_integrity_failure")
        if read_small(ws.path(SUMS)) != checksums(manifest, raw):
            raise PortableError("portable_checksums_mismatch")
        receipt = json.loads(read_small(ws.path(RECEIPT)))
        if (receipt["source"] != manifest.source.model_dump(mode="json") or receipt["result"] != "passed"
                or digest_json(receipt["exposure"]) != manifest.source.exposure_fingerprint):
            raise PortableError("portable_receipt_mismatch")
        return manifest
    except FileNotFoundError:
        raise PortableError("portable_file_missing") from None
    except (OSError, KeyError, ValueError, TypeError):
        raise PortableError("invalid_portable_bundle") from None


def _projection(source, binding) -> dict:
    contract = source.metadata["contract"]
    keys = ("model", "task", "class_order", "preprocessing", "model_settings")
    return {
        **{key: contract[key] for key in keys if key in contract},
        "profile": {key: value for key, value in contract["profile"].items()
                    if key not in {"initialization", "checkpoint"}},
        "calibration": {key: binding.calibration[key] for key in
                        ("artifact_fingerprint", "method", "target", "parameters")},
        "policy": {"artifact_fingerprint": binding.policy_fingerprint,
                   "calibration_fingerprint": binding.calibration["artifact_fingerprint"],
                   "selected": binding.policy["search"]["selected"]},
        "predicted_roi": binding.predicted_roi,
    }


def export_portable(workspace: Workspace, reference: str, expected_id: str,
                    profiles: tuple[RuntimeProfile, ...]) -> tuple[Path, PortableManifest]:
    research, (sources, bindings, exposure) = verify_bundle(workspace, reference, expected_id)
    if (not exposure["shared_protocol_verified"] or any(binding.diagnostic_roi or binding.calibration is None
            or binding.policy is None for binding in bindings.values())
            or any(str(sources[key].name) != MODELS[key] for key in MODELS)):
        raise PortableError("portable_source_unsupported")
    raw_research = workspace.path(reference).read_bytes()
    if type(research).model_validate_json(raw_research) != research:
        raise PortableError("portable_source_changed")
    source = PortableSource(
        bundle_id=research.bundle_id, manifest_sha256=hashlib.sha256(raw_research).hexdigest(),
        dataset_identity=research.config.dataset_identity,
        development_protocol_identity=exposure["development_protocol"]["identity"],
        exposure_fingerprint=digest_json(exposure),
    )
    receipt = {
        "source": source.model_dump(mode="json"), "result": "passed",
        "verified_on_utc": datetime.now(UTC).date().isoformat(),
        "verification": "ict_pipeline.inspection.bundle.verify_bundle",
        "verification_code": {**research.engine_code, **_code_files(["inspection/bundle.py"])},
        "exposure": exposure,
    }
    payloads = {RECEIPT: json_artifact_bytes(receipt), USAGE: USAGE_TEXT.encode()}
    components, checkpoints, files = {}, {}, {}
    for key in MODELS:
        item = sources[key]
        checkpoint = item.checkpoint_record
        relative = f"models/{key}/{checkpoint['path']}"
        checkpoints[relative] = Workspace(item.run).path(checkpoint["path"])
        entry = files[relative] = FileRecord(bytes=checkpoint["bytes"], sha256=checkpoint["sha256"])
        payloads[f"models/{key}/runtime.json"] = json_artifact_bytes(_projection(item, bindings[key]))
        component = {k: v for k, v in research.components[key].items() if k not in {"reference", "run"}}
        components[key] = {**component, "reference": relative, "epoch": checkpoint["epoch"],
                           "file": entry.model_dump(mode="json")}
    files.update({name: FileRecord(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                  for name, raw in payloads.items()})
    config = PortableConfig(
        dataset_identity=source.dataset_identity, development_protocol_identity=source.development_protocol_identity,
        detector=PortableDetector(task=research.config.detector.task, sha256=research.config.detector.sha256),
        fusion=research.config.fusion, profile=research.config.profile,
    )
    manifest = PortableManifest(
        portable_id="0" * 64, source=source, config=config, engine_code=engine_code(),
        profile_identity=research.profile_identity, fusion_identity=research.fusion_identity,
        components=components, files=files, runtime_profiles=profiles,
    )
    manifest = manifest.model_copy(update={"portable_id": identity(manifest)})
    raw = json_artifact_bytes(manifest.model_dump(mode="json"))
    read_manifest(raw, manifest.portable_id)
    target = workspace.path(f"{PORTABLE_ROOT}/{manifest.portable_id}", writable=True)
    lock = workspace.path(f"{PORTABLE_ROOT}/.locks", writable=True)
    with RunStore(lock, target.name).lock(wait_seconds=30):
        if target.exists():
            return target, verify_portable(target, manifest.portable_id)
        if disk_usage(target.parent).free < sum(record.bytes for record in files.values()) + 2 * MAX_MANIFEST_BYTES:
            raise PortableError("portable_insufficient_storage")
        with fresh_output(target, workspace.path(research.config.draft)) as stage:
            for name, data in {**payloads, MANIFEST: raw, SUMS: checksums(manifest, raw)}.items():
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            for name, path in checkpoints.items():
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, dest)
            verify_portable(stage, manifest.portable_id)
    return target, manifest


def portable_reference(workspace: Workspace, reference: str) -> Path | None:
    parts = workspace.relative_parts(reference)
    if parts[:2] != PORTABLE_ROOT.split("/"):
        return None
    if (len(parts) != 4 or parts[-1] != MANIFEST or len(parts[2]) != 64
            or any(c not in "0123456789abcdef" for c in parts[2])):
        raise PortableError("invalid_portable_reference")
    return workspace.path(reference).parent


USAGE_TEXT = """# ICT portable model usage

Research only. Deployment eligibility and redistribution have not been verified.
Independent Final Test, external generalization and production auto-normal remain unverified.
PatchCore's memory bank contains features derived from AI Hub SMT training images.
These source notices do not grant a license to redistribute the trained checkpoints.

- AI Hub SMT dataset: https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71900
- RF-DETR Large: https://rfdetr.roboflow.com/latest/faq/
- ConvNeXt V2-Tiny initialization (CC BY-NC 4.0): https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k
- Anomalib PatchCore: https://github.com/open-edge-platform/anomalib
- Wide ResNet initialization: https://huggingface.co/timm/wide_resnet50_2.tv2_in1k
"""
