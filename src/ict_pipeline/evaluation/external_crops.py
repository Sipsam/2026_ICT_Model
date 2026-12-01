"""Frozen component-model diagnostics on published solder-joint crops."""

import json
import re
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from ..data.archives import _parts, _portable_key
from ..data.grouping import Components, decoded_signature, image_pairs
from ..data.prepared_dataset import CLASSIFICATION_CLASSES, PreparedDataset
from ..data.preprocessing.console import fresh_output
from ..inspection.bundle import verify_bundle
from ..inspection.contracts import MAX_IMAGE_PIXELS
from ..inspection.service import ImageError, decode_image
from ..inspection.visual import VisualInspector
from ..workspace import atomic_write_json, digest_json
from .contracts import EvaluationError
from .prepared import _code_files, sha256

BUNDLE_ID = "bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d"
BUNDLE = f"outputs/bundles/{BUNDLE_ID}/bundle.json"
ULGER_VERSION = "2fddbaf6105f442faf760ba78a8f951d2e22ca97"
ULGER_SHA = "db25a453f06574147a719cce0277cf96721705e27d02dbd3763e73fe4fca75d5"
PCBSP_SHA = "1e135795835f04deccb0bc5fc1dd071c7fc944963e2cd5b76c6deff399c0de98"
PCBSP_MD5 = "e03643fdd3e467911b6994892f7412d6"
ULGER_LABELS = {
    "normal": "normal", "shifted_component": "misalignment", "short": "short",
    "excessive_solder": "other_defect", "insufficient_solder": "other_defect",
}
PCBSP_LABELS = {
    "good": "normal",
    **dict.fromkeys(("bridge", "dirty", "excess", "insuff", "lift", "no", "shift"), "binary_defect"),
}
PCBSP_CAPTURE = re.compile(r"^[bf]_(light[123])_([bi]\d+)_.*_b\d+_a0_y0_x0$")


@dataclass(frozen=True)
class Crop:
    member: str
    domain: str
    source_label: str
    target: str
    capture_group: str | None = None


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def _archive_members(archive: ZipFile) -> tuple[list[str], int]:
    names, seen = [], set()
    size = 0
    for item in archive.infolist():
        name = item.orig_filename.removesuffix("/") if item.is_dir() else item.orig_filename
        _parts(name)
        key = _portable_key(name)
        mode = stat.S_IFMT(item.external_attr >> 16)
        if key in seen or item.flag_bits & 1 or mode not in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG):
            raise EvaluationError("External ZIP contains duplicate names, links or unsupported members.")
        seen.add(key)
        if not item.is_dir():
            if item.file_size > 64 * 1024 * 1024:
                raise EvaluationError("External ZIP member exceeds the inspection byte budget.")
            names.append(name)
            size += item.file_size
    return sorted(names), size


def _ulger(names: list[str]) -> list[Crop]:
    root = f"solder-joint-dataset-{ULGER_VERSION}"
    result = []
    for name in names:
        parts = name.split("/")
        if parts == [root, "README.md"]:
            continue
        if (len(parts) != 3 or parts[0] != root or parts[1] not in ULGER_LABELS
                or Path(name).suffix not in (".png", ".tiff")):
            raise EvaluationError("Unexpected Ülger solder-joint source layout.")
        result.append(Crop(name, "passive_smd_and_ic", parts[1], ULGER_LABELS[parts[1]]))
    return result


def _pcbsp(names: list[str]) -> list[Crop]:
    included = set(names)
    result = []
    for name in names:
        parts = name.split("/")
        if parts[0] != "val_test" or len(parts) < 3 or parts[2] != "test" or not name.endswith(".jpg"):
            continue
        if len(parts) != 5:
            raise EvaluationError("Unexpected PCBSPDefect source test layout.")
        component, label, filename = parts[1], parts[3], parts[4]
        capture = PCBSP_CAPTURE.fullmatch(Path(filename).stem)
        if (component not in ("b_dip", "f_dip", "f_ffc") or label not in PCBSP_LABELS
                or capture is None or name.removesuffix(".jpg") + ".png" not in included):
            raise EvaluationError("Unexpected PCBSPDefect source test layout.")
        result.append(Crop(name, f"{component}/{capture[1]}", label, PCBSP_LABELS[label], capture[2]))
    return result


def _pixels(raw: bytes, member: str):
    if not member.endswith(".tiff"):
        return decode_image(raw, inspection_rgb=True)[1]
    from PIL import Image

    try:
        with Image.open(BytesIO(raw), formats=("TIFF",)) as image:
            if (image.mode != "RGB" or image.n_frames != 1 or image.tag_v2.get(274, 1) != 1
                    or image.width * image.height > MAX_IMAGE_PIXELS):
                raise ImageError("invalid_image")
            return image.copy()
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageError("invalid_image") from exc


def _source(path: Path, corpus: str) -> dict:
    digest = _hash_file(path)
    if corpus == "ulger" and digest == ULGER_SHA:
        return {
            "id": corpus, "tier": "B", "version": ULGER_VERSION, "sha256": digest,
            "url": f"https://codeload.github.com/furkanulger/solder-joint-dataset/zip/{ULGER_VERSION}",
            "published": "2023-05-19", "bytes": path.stat().st_size,
            "use": "Author-published research benchmark. No separate data license found.",
            "split": "all published crops; supplier provides no split",
            "mapping": ULGER_LABELS, "normal": "supplier_labeled_crop_normal",
        }
    if corpus == "pcbspdefect" and digest == PCBSP_SHA and _hash_file(path, "md5") == PCBSP_MD5:
        return {
            "id": corpus, "tier": "C", "version": "v1.0", "sha256": digest, "supplier_md5": PCBSP_MD5,
            "url": "https://zenodo.org/records/23307359/files/PCBSPDefect.zip?download=1",
            "published": "2023-09-21", "bytes": path.stat().st_size, "use": "CC BY 4.0; attribute Tsang et al.",
            "split": "supplier val_test/*/test; JPG only; all three illumination variants",
            "mapping": PCBSP_LABELS, "normal": "supplier_labeled_crop_normal",
            "mask_contract": "paired PNGs mark solder regions and are excluded from the model input and metrics",
        }
    raise EvaluationError("External archive differs from the pinned public release.")


def _code() -> dict:
    return _code_files(("evaluation/external_crops.py", "evaluation/external_crop_metrics.py",
                        "data/grouping.py", "inspection/visual_commands.py"))


def _population(archive, crops, development_hashes, progress) -> tuple[list[dict], dict]:
    rows, signatures = [], []
    decoded_groups = defaultdict(list)
    excluded = Counter()
    for index, crop in enumerate(crops, 1):
        raw = archive.read(crop.member)
        row = {"member": crop.member, "id": digest_json(crop.member), "domain": crop.domain,
               "source_label": crop.source_label, "target": crop.target, "sha256": sha256(raw)}
        rows.append(row)
        try:
            pixels = _pixels(raw, crop.member)
        except ImageError:
            row["exclusion"] = "unsupported_image"
            signatures.append(None)
        else:
            row["size"] = list(pixels.size)
            row["rgb_sha256"] = sha256(digest_json(row["size"]).encode() + pixels.tobytes())
            decoded_groups[row["rgb_sha256"]].append(index - 1)
            signatures.append((row["rgb_sha256"], decoded_signature(pixels)))
            if row["sha256"] in development_hashes:
                row["exclusion"] = "development_file_overlap"
        progress(index, len(crops))

    groups = Components(len(rows))
    exact_pairs = decoded_pairs = conflicting = 0
    capture_groups = {}
    for members in decoded_groups.values():
        exact_pairs += sum(count * (count - 1) // 2 for count in
                           Counter(rows[index]["sha256"] for index in members).values())
        decoded_pairs += len(members) * (len(members) - 1) // 2
        reasons = {rows[index].get("exclusion") for index in members}
        targets = {rows[index]["target"] for index in members}
        if "development_file_overlap" in reasons:
            for index in members:
                rows[index]["exclusion"] = "development_file_overlap"
        elif len(targets) > 1:
            conflicting += 1
            for index in members:
                rows[index]["exclusion"] = "conflicting_decoded_duplicate"
        else:
            for index in members[1:]:
                rows[index]["exclusion"] = "redundant_decoded_duplicate"
                groups.join(members[0], index)

    retained = [index for index, row in enumerate(rows) if "exclusion" not in row]
    for index, crop in enumerate(crops):
        if crop.capture_group is not None:
            groups.join(index, capture_groups.setdefault(crop.capture_group, index))
    evidence = []
    eligible = [signatures[index] for index in retained]
    for first, second, scores in image_pairs(eligible, hamming=4, max_mae=3.0):
        left, right = retained[first], retained[second]
        groups.join(left, right)
        evidence.append({"samples": [rows[left]["id"], rows[right]["id"]],
                         "same_target": rows[left]["target"] == rows[right]["target"], **scores})
    for members in groups.groups(retained):
        group = digest_json(sorted(rows[index]["id"] for index in members))
        for index in members:
            rows[index]["group"] = group
    excluded.update(row["exclusion"] for row in rows if "exclusion" in row)
    return rows, {
        "development_file_hashes": len(development_hashes),
        "matched_source_file_bytes": sum(row["sha256"] in development_hashes for row in rows),
        "cross_source_rgb_and_near_duplicates": "unverified; development per-image signatures unavailable",
        "cross_source_identifier_evidence": "no shared identifier namespace",
        "product_and_capture_session_independence": "unknown",
        "pretraining_exposure": "unknown exhaustively",
        "within_source_exact_pairs": exact_pairs, "within_source_decoded_pairs": decoded_pairs,
        "within_source_conflicting_duplicate_groups": conflicting, "within_source_near_pairs": evidence,
        "supplier_filename_capture_tokens": len(capture_groups),
        "exclusions": dict(excluded), "eligible": len(retained), "status": "external_diagnostic",
    }


def prepare(workspace, archive_ref: str, corpus: str, output_ref: str, progress) -> str:
    archive_path = workspace.path(archive_ref)
    output = workspace.path(output_ref, writable=True)
    source = _source(archive_path, corpus)
    manifest, _ = verify_bundle(workspace, BUNDLE, BUNDLE_ID)
    dataset = PreparedDataset(workspace, manifest.config.draft, expected_identity=manifest.config.dataset_identity)
    with ZipFile(archive_path) as archive:
        names, unpacked_bytes = _archive_members(archive)
        crops = _ulger(names) if corpus == "ulger" else _pcbsp(names)
        rows, audit = _population(archive, crops, dataset.pixel_fingerprints(), progress)
    source.update({"reference": archive_ref, "modified_utc": datetime.fromtimestamp(
        archive_path.stat().st_mtime, timezone.utc).isoformat(), "unpacked_bytes": unpacked_bytes,
        "archive_files": len(names), "source_filename_manifest": digest_json(names)})
    protocol = {
        "version": 1, "role": "external_diagnostic", "bundle_id": manifest.bundle_id,
        "development_dataset": dataset.identity, "development_protocol": manifest.config.development_protocol_identity,
        "source": source, "population": rows, "independence": audit, "code": _code(),
        "input": "dataset_provided_crop", "device": "CUDA fp32; sequential batch size 1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rules": {
            "labels": "supplier crop labels; no verified normals; retain full six-class prediction space",
            "duplicates": "compare development source and crop file SHA-256; exclude matching RGB groups and "
                          "conflicting crop truths; keep the first member per remaining exact RGB group",
            "uncertainty": "95% percentile bootstrap of dHash/thumbnail similarity clusters, joined by "
                           "supplier filename capture token where available; 500 replicates, seed 71900",
            "near": {"hamming": 4, "thumbnail_mae": 3.0},
            "warmup": "three synthetic 64x64 RGB crops",
            "failure": "keep denominator for operating recall; score metrics use available predictions",
            "calibration": "unchanged predicted-ROI calibration applied to supplier crops as a transfer diagnostic",
            "scores": "six-class argmax plus frozen classifier and anomaly threshold signals, evaluated separately",
            "evidence": "first two members in archive order for each of six predefined result categories",
            "fine_crop_short_side_edges": [32, 64, 128],
        },
    }
    if not audit["eligible"] or _hash_file(archive_path) != source["sha256"]:
        raise EvaluationError("Empty population or external archive changed during preparation.")
    identity = digest_json(protocol)
    with fresh_output(output, archive_path) as stage:
        atomic_write_json(stage / "protocol.json", {**protocol, "identity": identity})
    return identity


def _protocol(workspace, reference: str, identity: str) -> dict:
    protocol = json.loads(workspace.path(reference).read_bytes())
    if (protocol.pop("identity") != identity or digest_json(protocol) != identity or
            protocol["role"] != "external_diagnostic" or protocol["bundle_id"] != BUNDLE_ID):
        raise EvaluationError("External crop protocol identity or evaluation role differs.")
    return protocol


def _predict(inspector, pixels, identifier, device, synchronize):
    from types import SimpleNamespace

    from ..inspection.contracts import VisualError
    from ..inspection.visual import VisualResult

    row, durations = {}, {}
    output = VisualResult({}, pixels)
    roi = SimpleNamespace(roi_id=identifier, crop_bounds=(0, 0, *pixels.size))
    for name, predict, destination in (("classification", inspector._classify, None),
                                        ("anomaly", inspector._anomaly, output)):
        started = perf_counter()
        try:
            inspector._check_budget(name, started)
            row[name] = predict(pixels, roi, destination)
            synchronize(device)
        except Exception as error:
            if isinstance(error, (MemoryError, VisualError)) or type(error).__name__ == "OutOfMemoryError":
                raise
            row[name] = {"failures": [{"stage": name, "code": "component_execution_failed"}]}
        durations[name] = (perf_counter() - started) * 1000
    row["ms"] = durations
    return row, output


def _example_kind(sample, row):
    classifier = row["classification"]
    anomaly = row["anomaly"]
    target = sample["target"]
    if classifier["failures"] or anomaly["failures"]:
        return "inference_failure"
    if target == "normal" and anomaly.get("anomaly_signal"):
        return "normal_anomaly_signal"
    if target != "normal" and not classifier.get("defect_signal") and not anomaly.get("anomaly_signal"):
        return "defect_without_threshold_evidence"
    if target == "other_defect" and not classifier.get("defect_signal") and anomaly.get("anomaly_signal"):
        return "other_defect_anomaly_signal_only"
    if target in CLASSIFICATION_CLASSES[1:] and classifier.get("defect_signal"):
        return "correct_known_type" if classifier["predicted_class"] == target else "incorrect_known_type"
    return None


def _save_example(stage, output, row, sample, category):
    from ..inspection.visual_commands import _visualizations

    folder = stage / "examples" / sample["id"]
    folder.mkdir(parents=True)
    classifier, anomaly = row["classification"], row["anomaly"]
    box = (0, 0, *output.pixels.size)
    # The full crop rectangle locates the supplied input for visualization.
    output.record["objects"] = [{
        "roi": {"roi_id": sample["id"], "validated_box": box},
        "decision": {"state": "review_required", "defect_type": "supplied_crop"},
        "anomaly": anomaly,
    }]
    _visualizations(output, folder)
    atomic_write_json(folder / "example.json", {
        "category": category, "supplier_label": sample["source_label"], "target": sample["target"],
        "classifier": classifier, "anomaly": anomaly, "visualizations": output.record["visualizations"],
    })


def run(workspace, protocol_ref, identity, output_ref, resources, progress):
    from PIL import Image
    import torch

    from .external_crop_metrics import summarize

    protocol = _protocol(workspace, protocol_ref, identity)
    archive_path = workspace.path(protocol["source"]["reference"])
    if _hash_file(archive_path) != protocol["source"]["sha256"] or protocol["code"] != _code():
        raise EvaluationError("Protocol code or source archive changed.")
    if not resources.device.startswith("cuda") or not torch.cuda.is_available():
        raise EvaluationError("The frozen diagnostic runtime requires CUDA.")
    output = workspace.path(output_ref, writable=True)
    if not output.relative_to(workspace.root).is_relative_to("outputs/evaluation"):
        raise EvaluationError("Store external evaluation under outputs/evaluation.")
    if output.exists():
        raise EvaluationError("External result already exists. Verify the recorded evaluation.")
    manifest, verified = verify_bundle(workspace, BUNDLE, BUNDLE_ID)
    started = perf_counter()
    sources, bindings, exposure = verified
    roi_sources = {name: sources[name] for name in ("classification", "anomaly")}
    roi_bindings = {name: bindings[name] for name in roi_sources}
    inspector = VisualInspector.from_verified(manifest.config, resources, (roi_sources, roi_bindings, exposure),
                                               started=started)
    device = inspector.predictors["classification"].device
    if device != inspector.predictors["anomaly"].device:
        raise EvaluationError("Component predictors must share a CUDA device.")
    torch.cuda.synchronize(device)
    loading_ms = (perf_counter() - started) * 1000
    torch.cuda.reset_peak_memory_stats(device)
    warmup = []
    for color in ((0, 0, 0), (85, 116, 94), (255, 255, 255)):
        record, _ = _predict(inspector, Image.new("RGB", (64, 64), color), "warmup", device, torch.cuda.synchronize)
        if any(record[name]["failures"] for name in roi_sources):
            raise EvaluationError("Synthetic component warm-up failed.")
        warmup.append(record["ms"])

    access = workspace.path(f"outputs/evaluation/external-access/{identity}", writable=True)
    access.parent.mkdir(parents=True, exist_ok=True)
    access.mkdir(exist_ok=False)
    receipt = {"status": "started", "role": protocol["role"], "purpose": "frozen crop transfer diagnostic",
               "protocol": identity, "bundle_id": BUNDLE_ID, "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(access / "access.json", receipt)
    population = [row for row in protocol["population"] if "exclusion" not in row]
    rows, examples = [], Counter()
    with fresh_output(output, archive_path) as stage, ZipFile(archive_path) as archive:
        wall = perf_counter()
        for index, sample in enumerate(population, 1):
            began = perf_counter()
            raw = archive.read(sample["member"])
            pixels = _pixels(raw, sample["member"])
            if sha256(raw) != sample["sha256"] or list(pixels.size) != sample["size"]:
                raise EvaluationError("External image changed after the population freeze.")
            row, visualization = _predict(inspector, pixels, sample["id"], device, torch.cuda.synchronize)
            row.update(id=sample["id"], total_ms=(perf_counter() - began) * 1000)
            category = _example_kind(sample, row)
            if category and examples[category] < 2:
                _save_example(stage, visualization, row, sample, category)
                examples[category] += 1
            rows.append(row)
            progress(index, len(population))
        elapsed = perf_counter() - wall
        if _hash_file(archive_path) != protocol["source"]["sha256"]:
            raise EvaluationError("External archive changed during evaluation.")
        runtime = {
            "loading_ms": loading_ms, "warmup_ms": warmup, "sequential_wall_seconds": elapsed,
            "sequential_crops_per_sec": len(rows) / elapsed, "gpu_name": torch.cuda.get_device_name(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "models": {key: value["runtime"] for key, value in inspector.provenance["models"].items()},
        }
        try:
            import resource
        except ImportError:
            runtime["host_peak_rss_kib_linux"] = None
        else:
            import sys

            runtime["host_peak_rss_kib_linux"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                   if sys.platform.startswith("linux") else None)
        report = summarize(population, rows)
        predictions = stage / "predictions.json"
        atomic_write_json(predictions, {"protocol": identity, "rows": rows})
        report.update(protocol=identity, bundle_id=BUNDLE_ID, source=protocol["source"], runtime=runtime,
                      examples=dict(examples), predictions_sha256=_hash_file(predictions))
        atomic_write_json(stage / "report.json", report)
    receipt.update(status="complete", completed_at=datetime.now(timezone.utc).isoformat(),
                   report=output_ref + "/report.json", report_sha256=_hash_file(output / "report.json"))
    atomic_write_json(access / "access.json", receipt)
    return report["predictions_sha256"]


def verify(workspace, protocol_ref, identity, output_ref):
    from .external_crop_metrics import summarize

    protocol = _protocol(workspace, protocol_ref, identity)
    output = workspace.path(output_ref)
    receipt_path = workspace.path(f"outputs/evaluation/external-access/{identity}/access.json")
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["status"] != "complete" or receipt["report"] != output_ref + "/report.json"
            or receipt["report_sha256"] != _hash_file(output / "report.json")):
        raise EvaluationError("External report differs from its completion receipt.")
    report = json.loads((output / "report.json").read_bytes())
    path = output / "predictions.json"
    predictions = json.loads(path.read_bytes())
    if (report["protocol"] != identity or predictions["protocol"] != identity
            or _hash_file(path) != report["predictions_sha256"]):
        raise EvaluationError("External predictions differ from the frozen evaluation.")
    metrics = summarize([row for row in protocol["population"] if "exclusion" not in row], predictions["rows"])
    if any(report[key] != value for key, value in metrics.items()):
        raise EvaluationError("External metrics cannot be reproduced from the recorded predictions.")
    return report["predictions_sha256"]
